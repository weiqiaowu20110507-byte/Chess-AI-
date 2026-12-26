"""Enumerate and fingerprint all Python sources belonging to an engine snapshot."""

import hashlib
from pathlib import Path


def source_files(entry_point):
    entry_point = Path(entry_point).resolve()
    files = {entry_point.name: entry_point}
    package = entry_point.parent / 'chess_engine'
    if package.is_dir():
        files.update((str(path.relative_to(entry_point.parent)), path)
                     for path in sorted(package.rglob('*.py')))
    return files


def source_manifest(entry_point):
    return {name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in source_files(entry_point).items()}
