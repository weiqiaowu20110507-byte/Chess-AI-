"""Freeze an NNUE engine source file and checkpoint for later comparisons.

Usage:
    python3 freeze_nnue_baseline.py phase1
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from datetime import datetime, timezone

from engine_sources import source_files, source_manifest


PROJECT = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_copy(source, destination):
    temporary = destination.with_name(destination.name + '.tmp')
    shutil.copy2(source, temporary)
    os.replace(temporary, destination)


def freeze(name, source, weights, root, description=''):
    if not re.fullmatch(r'[A-Za-z0-9._-]+', name):
        raise ValueError('baseline name may contain only letters, numbers, dot, underscore, and dash')
    source = source.resolve()
    weights = weights.resolve()
    root = root.resolve()
    destination = root / name
    if destination.exists():
        raise FileExistsError(f'baseline already exists: {destination}')
    if not source.is_file():
        raise FileNotFoundError(source)
    if not weights.is_file():
        raise FileNotFoundError(weights)

    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{name}.', dir=root))
    try:
        frozen_source = staging / 'chess_nnue.py'
        frozen_weights = staging / 'chess_nnue_weights.pt'
        atomic_copy(source, frozen_source)
        for relative_path, module_source in source_files(source).items():
            if module_source == source:
                continue
            module_destination = staging / relative_path
            module_destination.parent.mkdir(parents=True, exist_ok=True)
            atomic_copy(module_source, module_destination)
        atomic_copy(weights, frozen_weights)
        notes = PROJECT / 'ENGINE_NOTES.md'
        if notes.is_file():
            atomic_copy(notes, staging / 'ENGINE_NOTES.md')
        manifest = {
            'schema_version': 1,
            'name': name,
            'description': description,
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'source': {
                'original_path': str(source),
                'file': frozen_source.name,
                'bytes': frozen_source.stat().st_size,
                'sha256': sha256(frozen_source),
            },
            'source_files': source_manifest(frozen_source),
            'checkpoint': {
                'original_path': str(weights),
                'file': frozen_weights.name,
                'bytes': frozen_weights.stat().st_size,
                'sha256': sha256(frozen_weights),
            },
        }
        manifest_path = staging / 'manifest.json'
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        os.replace(staging, destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--source', type=Path, default=PROJECT / 'chess_nnue.py')
    parser.add_argument('--weights', type=Path, default=PROJECT / 'chess_nnue_weights.pt')
    parser.add_argument('--root', type=Path, default=PROJECT / 'baselines')
    parser.add_argument('--description', default='')
    args = parser.parse_args()
    try:
        destination, manifest = freeze(
            args.name, args.source, args.weights, args.root, args.description)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.error(str(exc))
    print(f"Frozen baseline: {destination}")
    print(f"Source SHA-256:     {manifest['source']['sha256']}")
    print(f"Checkpoint SHA-256: {manifest['checkpoint']['sha256']}")


if __name__ == '__main__':
    main()
