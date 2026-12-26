"""NNUE chess engine public API and command-line entry point.

Play:  python3 chess_nnue.py
Train: python3 chess_nnue.py --train

Implementation lives in chess_engine/. Existing imports and configurable
module attributes remain supported through this compatibility entry point.
"""

import importlib.util as _compat_importlib
from pathlib import Path as _CompatPath
import sys as _compat_sys
import types as _compat_types


_compat_root = _CompatPath(__file__).resolve().parent
_compat_package_path = _compat_root / 'chess_engine' / '__init__.py'
# Exact-path benchmark/match imports need independent package state, just as
# loading independent copies of the former single-file engine did.
_compat_package_name = (
    'chess_engine' if __name__ in ('chess_nnue', '__main__', '__mp_main__')
    else __name__.replace('.', '_') + '_engine')
_compat_package = _compat_sys.modules.get(_compat_package_name)
if (_compat_package is None
        or _CompatPath(_compat_package.__file__).resolve() != _compat_package_path):
    _compat_spec = _compat_importlib.spec_from_file_location(
        _compat_package_name, _compat_package_path,
        submodule_search_locations=[str(_compat_package_path.parent)])
    if _compat_spec is None or _compat_spec.loader is None:
        raise ImportError(f'Cannot load chess engine package at {_compat_package_path}')
    _compat_package = _compat_importlib.module_from_spec(_compat_spec)
    _compat_sys.modules[_compat_package_name] = _compat_package
    _compat_spec.loader.exec_module(_compat_package)

_compat_owners = _compat_package.EXPORT_OWNERS
_compat_targets = {
    name: tuple(module for module in _compat_package.MODULES
                if name in vars(module))
    for name in _compat_owners}
__all__ = sorted(name for name in _compat_owners if not name.startswith('_'))


class _EngineAPI(_compat_types.ModuleType):
    """Forward legacy settings and patches to the modules that consume them."""
    def __getattr__(self, name):
        owner = _compat_owners.get(name)
        if owner is not None:
            return getattr(owner, name)
        raise AttributeError(f'module {self.__name__!r} has no attribute {name!r}')

    def __setattr__(self, name, value):
        if name in _compat_owners:
            for module in _compat_targets[name]:
                setattr(module, name, value)
        else:
            super().__setattr__(name, value)

    def __delattr__(self, name):
        if name in _compat_owners:
            for module in _compat_targets[name]:
                if name in vars(module):
                    delattr(module, name)
        else:
            super().__delattr__(name)

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(_compat_owners))


_compat_sys.modules[__name__].__class__ = _EngineAPI

if __name__ == '__main__':
    _compat_package.cli.run_cli()
