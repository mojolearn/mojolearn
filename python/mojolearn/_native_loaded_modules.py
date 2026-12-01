# SPDX-License-Identifier: Apache-2.0
"""Import-time canonical module and native-export connections."""
import array
import _thread
import builtins
import itertools
import mmap
import math  # exact integer exports only; see the connect_module('math', ...) call below
import numbers
import operator
import os
import posix
import sys
import types
import warnings

CONNECTIONS = ()


def stdlib_module_hook(name, fields):
    """True when `fields['__getattr__']` is the standard library's own
    module-level hook of the stdlib module `fields['__name__']` (`name`, the
    connection key, is not trusted for this): a plain function defined in that
    module (its `__module__`/`__qualname__`), whose code comes from the
    module's own source file inside this interpreter's stdlib directory (or
    the frozen copy of it). Third-party and user modules, and any hook defined
    elsewhere, are not admitted."""
    # glue: import-time provenance check of one fixed module attribute
    import sysconfig
    # The module's own name decides, not the connection key: a connection
    # may be registered under another key than the module's __name__.
    name = fields.get('__name__')
    hook = fields.get('__getattr__')
    if type(name) is not str or name not in sys.stdlib_module_names or type(hook) is not types.FunctionType:
        return False
    if hook.__module__ != name or hook.__qualname__ != '__getattr__':
        return False
    spec = fields.get('__spec__')
    origin = getattr(spec, 'origin', None)
    source = hook.__code__.co_filename
    if origin == 'frozen':
        return source in ('<frozen ' + name + '>', fields.get('__file__'))
    if type(origin) is not str or type(source) is not str:
        return False
    stdlib = os.path.realpath(sysconfig.get_paths()['stdlib'])
    origin = os.path.realpath(origin)
    return (os.path.realpath(source) == origin
            and os.path.commonpath((stdlib, origin)) == stdlib)


def connect_module(name, module, export_names):
    # glue: fixed modules register during package setup, before any operation;
    # native lookups consume the immutable records and never call this helper.
    global CONNECTIONS
    if type(name) is not str or type(module) is not types.ModuleType:
        raise TypeError('native module setup requires a name and an exact module')
    if type(export_names) is not tuple or any(type(key) is not str for key in export_names):  # glue: validate fixed export metadata at import
        raise TypeError('native module exports require an exact string tuple')
    if any(record[0] == name for record in CONNECTIONS):  # glue: reject duplicate import-time ownership
        raise TypeError('native module is already connected: ' + name)
    fields = types.ModuleType.__dict__['__dict__'].__get__(module)
    if '__getattr__' in fields:
        if not stdlib_module_hook(name, fields):
            raise TypeError('native module setup cannot retain module attribute hooks')
        # CPython's own module-level hook (e.g. `types.__getattr__` on 3.13):
        # native lookups read the namespace dict and never call it; it is
        # pinned like an export, so replacing it refuses at the next lookup.
        export_names = export_names + ('__getattr__',)
    exports = tuple((key, fields[key]) for key in export_names)  # glue: retain exact export identities at import
    CONNECTIONS += ((name, module, exports),)


# glue: snapshot only exports consumed by native helpers; mutable process data
# such as sys.stdout and the application's __import__ hook are not called or
# restricted by these connections. Changes to a relevant export refuse.
connect_module('builtins', builtins, tuple(name for name in vars(builtins)  # glue: fixed builtin native APIs and exception classes
                                          if not name.startswith('__')))
connect_module('sys', sys, ('modules',))
connect_module('array', array, ('array',))
# mmap: the exact mapped-file exporter that lm_corpus and the safetensors checkpoint reader
# connect (providers/python/borrowed_buffer_pyapi_unpack.mojo connect_native_mmap_exporter).
connect_module('mmap', mmap, ('mmap',))
# Resident fold storage admits an exact native thread-local object before
# reading its dictionary. This standard-library owner is needed even when
# NumPy is absent; connect the consumed type once rather than importing at use.
connect_module('_thread', _thread, ('_local', 'LockType', 'RLock'))  # LockType, RLock: PCS RNG lock admission (providers/python/pcs_rng_pyapi_pack.mojo; NumPy 2.5 holds an RLock)
# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (the `_struct` connection: only SmallMLPTrainer's item reader, bindings/small_mlp_items_door.mojo, read it.)
connect_module('operator', operator, tuple(name for name in vars(operator)  # glue: fixed scalar/index operator exports
                                          if not name.startswith('_')))
# glue: only the exact integer-valued math exports the model-selection
# bindings read (bindings/msel_search_door.mojo floor, msel_common.mojo ceil,
# msel_split.mojo comb). libm transcendental math (sin, exp, sqrt, log, pow...)
# is platform-dependent and forbidden in the runtime; exact rounding to an
# integer and exact binomials are not arithmetic the platform can vary. The
# platform-math audit (packaging/portable_math/wheel.py MATH_EXACT_EXPORTS)
# parses this tuple and refuses any name outside its exact allowlist.
connect_module('math', math, ('floor', 'ceil', 'comb'))
connect_module('itertools', itertools, tuple(name for name in vars(itertools) if not name.startswith('_')))  # glue: fixed native iterator types
connect_module('os', os, ('stat', 'urandom', 'getcwd', 'strerror'))
# The Samba checkpoint file calls (bindings/samba_checkpoint_native_unpack.mojo): one
# exclusive create, fsync, close and rename per save, fstat per load.
connect_module('posix', posix, ('open', 'close', 'fsync', 'rename', 'unlink', 'urandom', 'fstat',
                                'O_WRONLY', 'O_CREAT', 'O_EXCL'))
connect_module('types', types, ('ModuleType', 'SimpleNamespace', 'MemberDescriptorType', 'MethodDescriptorType',
                                'MethodType', 'BuiltinFunctionType', 'GetSetDescriptorType'))
connect_module('warnings', warnings, ())  # warning filters are mutable native configuration, validated by their owner
# TargetEncoder's user-cv test reads numbers.Integral through this connection
# instead of importing the module on every fit_transform.
connect_module('numbers', numbers, ('Integral', 'Real', 'Complex'))  # Real: user-object kinds (bindings/user_objects_native_door.mojo); Complex: bindings/labels_admission_unpack.mojo scalar kinds

#: The isinstance targets the native owners' contexts carry for "a real number" and "an integer"
#: (trees_real_type, labels_integral_type, integral_type, ...). isinstance(v, REAL_TYPES) is exactly
#: isinstance(v, numbers.Real) (int and float are Real), but an exact int or float matches a leading
#: concrete class by CPython's type test and never enters ABCMeta.__instancecheck__, which is Python
#: (abc.py) and ran once or twice per admitted setting (census py-census-30, 2026-11-15: 14 public
#: members, e.g. GradientBoosting() ran 5 ABC frames per call). A NumPy scalar or another registered
#: number still reaches the ABC, as before; bool is a subclass of int and matches without it.
REAL_TYPES = (int, float, numbers.Real)
INTEGRAL_TYPES = (int, numbers.Integral)


# glue: exact standard path identities, connected before any product operation.
# Python 3.13's split pathlib adds two named stdlib bases; other supported
# layouts lack that module. Never authorize an arbitrary current __mro__.
from pathlib import PosixPath, PurePosixPath, Path, PurePath
try:
    from pathlib._abc import PathBase, PurePathBase
except ImportError:
    PATH_BASES = (PosixPath, PurePosixPath, Path, PurePath, object)
else:
    PATH_BASES = (PosixPath, PurePosixPath, Path, PurePath, object, PathBase, PurePathBase)
PATH_TYPES = (PosixPath, PurePosixPath)
# glue: exact mapping storage a native owner admits for a caller mapping (a
# torch `state_dict()` is an OrderedDict); subclasses with their own
# keys/__getitem__ protocols are refused, never called.
from collections import OrderedDict
MAPPING_TYPES = (dict, OrderedDict)
connect_module('mojolearn._native_loaded_modules', sys.modules[__name__], ('PATH_TYPES', 'PATH_BASES', 'MAPPING_TYPES'))
