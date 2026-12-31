"""Build the distributable ZIP: ``dist/RAGFlow_AI_Complete_Project.zip``.

Run from the project root::

    python scripts/make_zip.py

The archive holds the source code, sample documents, tests, evaluation files and docs. It
leaves out virtual environments, caches, ``.env`` files, uploaded documents, databases and
vector stores. Before writing anything it scans the files to be packed for things that
should never be published (API keys, private keys, absolute home-directory paths) and
stops with a list if it finds any.
"""

from __future__ import annotations

import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "dist" / "RAGFlow_AI_Complete_Project.zip"
TOP_LEVEL_FOLDER = "ragflow-ai"

EXCLUDED_DIRS = {
    ".venv", "venv", "env", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".git",
    ".claude", ".demo_data", "dist", "build", ".idea", ".vscode", ".work", "node_modules",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".zip", ".log", ".sqlite", ".sqlite3", ".db"}
EXCLUDED_NAMES = {".env", ".secret_key", "Thumbs.db", ".DS_Store"}
KEEP_EMPTY_MARKERS = {"data/uploads/.gitkeep", "data/chroma_db/.gitkeep"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".toml", ".ini", ".yml", ".yaml", ".json", ".example", ".cfg", ".svg", ".html", ".css", ".gitignore", ".dockerignore", ""}

# Things that must never end up in a public repository.
SECRET_PATTERNS = {
    "private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "OpenAI/Anthropic-style key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "Windows home path": re.compile(r"[A-Za-z]:\\Users\\[^\\\s]+", re.IGNORECASE),
    "Unix home path": re.compile(r"(?<![\w.])/(?:home|Users)/[a-z0-9._-]+/", re.IGNORECASE),
}
# Placeholder paths that appear in documentation on purpose.
ALLOWED_PATH_PLACEHOLDERS = ("<you>", "<your", "YourName", "your-name", "username", "<user>", "%USERNAME%", "/home/app/")  # last: the Docker image's user


def included_files() -> list[Path]:
    files = []
    for folder, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)  # prune: never descend into .venv etc.
        for name in sorted(filenames):
            path = Path(folder, name)
            relative = path.relative_to(ROOT)
            posix = relative.as_posix()
            if name in EXCLUDED_NAMES or (name.startswith(".env") and name != ".env.example"):
                continue
            if path.suffix.lower() in EXCLUDED_SUFFIXES:
                continue
            if relative.parts[0] == "data" and posix not in KEEP_EMPTY_MARKERS:
                continue  # uploaded documents, SQLite database, vector store
            files.append(path)
    return sorted(files)


def scan(files: list[Path]) -> list[str]:
    """Return human-readable problems found in text files."""
    problems = []
    for path in files:
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {"Dockerfile", "LICENSE", ".gitignore"}:
            continue
        if path == Path(__file__).resolve():
            continue  # this file contains the patterns themselves
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for label, pattern in SECRET_PATTERNS.items():
            for match in pattern.finditer(text):
                if label.endswith("path") and any(token in match.group(0) for token in ALLOWED_PATH_PLACEHOLDERS):
                    continue
                line = text.count("\n", 0, match.start()) + 1
                problems.append(f"{path.relative_to(ROOT).as_posix()}:{line}: {label}: {match.group(0)[:40]}")
    return problems


def main() -> int:
    files = included_files()
    problems = scan(files)
    if problems:
        print("Refusing to build the ZIP. Remove or generalise these first:\n  " + "\n  ".join(problems))
        return 1
    OUTPUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            archive.write(path, f"{TOP_LEVEL_FOLDER}/{path.relative_to(ROOT).as_posix()}")
    size_kb = OUTPUT.stat().st_size / 1024
    print(f"Wrote {OUTPUT} ({len(files)} files, {size_kb:,.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
