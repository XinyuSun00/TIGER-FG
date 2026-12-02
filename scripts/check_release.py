"""Scan release sources, including untracked files, without exposing matched values."""
import argparse
import ast
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys
from urllib.parse import urlsplit
import zipfile


PATTERNS = {
    "credential assignment": re.compile(
        r'''(?i)(?:api[_-]?key|access[_-]?token|client[_-]?secret|password|secret)["']?\s*[:=]\s*(?:"[^"\s]{8,}"|'[^'\s]{8,}'|[A-Za-z0-9_./+=-]{12,})'''),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "provider credential": re.compile(r"(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16})"),
    "absolute filesystem path": re.compile(r'''(?:^|[\s"'`=(])(?:/[A-Za-z_][^\s"'`<>]*|[A-Za-z]:[\\/][^\s"'`<>]+)'''),
    "IP address": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "email address": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "home-directory shorthand": re.compile(r"(?:~[A-Za-z0-9_.-]*/|\$(?:HOME|USER|USERNAME)\b|\$\{(?:HOME|USER|USERNAME)\})"),
}
URL_PATTERN = re.compile(r'''https?://[^\s<>"'`]+''')
PUBLIC_HOSTS = {"huggingface.co", "download.pytorch.org"}
ALLOWED_SUFFIXES = {".py", ".md", ".toml", ".txt", ".yaml", ".yml", ".json", ".jsonl"}
IGNORED_PARTS = {".git", "__pycache__", ".pytest_cache", ".venv", "data", "outputs", "checkpoints", "build", "dist"}


def release_files(root):
    # Inspect untracked sources too; git ls-files alone can miss newly added secrets.
    return sorted(p for p in root.rglob("*") if p.is_file()
                  and not (set(p.relative_to(root).parts) & IGNORED_PARTS)
                  and not any(part.endswith(".egg-info") for part in p.relative_to(root).parts))


def scan_text(name, content, forbidden=()):
    findings = []
    for number, line in enumerate(content.splitlines(), 1):
        for label, pattern in PATTERNS.items():
            if pattern.search(line):
                findings.append((name, number, label))
        for term in forbidden:
            if term.casefold() in line.casefold():
                findings.append((name, number, "forbidden identity or term"))
        for match in URL_PATTERN.finditer(line):
            url = urlsplit(match.group())
            host = url.hostname
            if host is None or host not in PUBLIC_HOSTS or url.username or url.password:
                findings.append((name, number, "unapproved endpoint or URL credentials"))
    if any(term.casefold() in str(name).casefold() for term in forbidden):
        findings.append((name, 0, "forbidden filename"))
    if str(name).endswith(".py"):
        try:
            tree = ast.parse(content)
        except SyntaxError:
            return findings + [(name, 0, "invalid Python source")]
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                continue
            if isinstance(parents.get(node), ast.JoinedStr):
                continue
            value = node.value
            if len(value) > 1 and (PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute()):
                findings.append((name, node.lineno, "absolute path literal"))
    return findings


def scan_source(root, forbidden):
    files, findings = release_files(root), []
    for path in files:
        name = path.relative_to(root)
        if path.is_symlink():
            findings.append((name, 0, "symbolic link"))
            continue
        if path.suffix not in ALLOWED_SUFFIXES and path.name not in {".gitignore", "LICENSE"}:
            findings.append((name, 0, "unexpected file type"))
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeError:
            findings.append((name, 0, "binary content"))
            continue
        findings.extend(scan_text(name, content, forbidden))
    return len(files), findings


def scan_archive(path, forbidden):
    findings = []
    with zipfile.ZipFile(path) as archive:
        entries = [entry for entry in archive.infolist() if not entry.is_dir()]
        for entry in entries:
            name = PurePosixPath(entry.filename)
            if name.is_absolute() or ".." in name.parts or (set(name.parts) & IGNORED_PARTS):
                findings.append((name, 0, "unexpected archive path"))
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                findings.append((name, 0, "archive symbolic link"))
            if name.suffix not in ALLOWED_SUFFIXES and name.name not in {".gitignore", "LICENSE"}:
                findings.append((name, 0, "unexpected archive file type"))
                continue
            try:
                content = archive.read(entry).decode("utf-8")
            except UnicodeError:
                findings.append((name, 0, "archive binary content"))
                continue
            findings.extend(scan_text(name, content, forbidden))
            if entry.comment or entry.extra:
                findings.append((name, 0, "archive extra metadata"))
        if archive.comment:
            findings.append(("archive", 0, "archive comment"))
    return len(entries), findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--archive", help="Also inspect a source ZIP archive")
    parser.add_argument("--forbid", action="append", default=[], help="Additional literal identity or term to reject")
    args = parser.parse_args()
    count, findings = scan_source(Path(args.root), args.forbid)
    if not count:
        raise SystemExit("No release files found")
    if args.archive:
        archive_count, archive_findings = scan_archive(args.archive, args.forbid)
        count += archive_count
        findings.extend(archive_findings)
    for name, line, label in findings:
        print(f"{name}:{line}: {label}")
    print(f"Checked {count} source/archive entries; {len(findings)} findings")
    sys.exit(bool(findings))


if __name__ == "__main__":
    main()
