"""Import-time native descriptor admission; no compiled product claim."""
from pathlib import Path
import collections
import sys
import threading
from types import MemberDescriptorType, ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

ROOT = Path(__file__).resolve().parents[1]


class Array:
    __slots__ = ('_store', '_base', '_pin', '_mv', '_addr', '_readonly', 'shape',
                 'dtype', 'ndim', 'size', 'nbytes', 'itemsize', 'strides', 'order')


class Rows:
    __slots__ = ('_owner',)


class Scope:
    __slots__ = ('_owner',)


class ResidentScope:
    __slots__ = ('min_words', '_scope')


class Resident:
    __slots__ = ('_owner',)

    def take(self):
        raise AssertionError("import-time metadata must never call take")


class Cache:
    __slots__ = ('_owner',)

    def get(self, value):
        raise AssertionError("import metadata must never call get")


def connect(native_entry=len, store_binding=None, backend_fields=None):
    package = ModuleType('mojolearn')
    package.__path__ = [str(ROOT / 'bindings/mojolearn')]
    arena = ModuleType('mojolearn._arena_io')
    arena.DeviceRows = Rows
    arena.DeviceCache = Cache
    arena._Scope = Scope
    arena.resident = ResidentScope
    arena._LOCAL = threading.local()
    selection = ModuleType('mojolearn.model_selection')
    selection._Resident = Resident
    buffers = ModuleType('mojolearn._buffer')
    buffers._native = lambda name: native_entry
    arrays = ModuleType('mojolearn._array')
    arrays.Array = Array
    bridge = ModuleType('mojolearn._native_classical_bridge')
    bridge._numpy_free_context = lambda: {'array_class': Array}
    tokenizer = ModuleType('mojolearn._native_host_owner')
    # _mode's import-time generic slots (4fe4a53c9d) connect three more
    # compiled entries. The descriptor factory is a builtin that hands back
    # the standard object.__getattribute__, so the inert fixture keeps
    # ordinary attribute reads on PublicOutputsMixin.
    standard_getattribute = collections.defaultdict(lambda: object.__getattribute__).__missing__
    tokenizer._binding = lambda: SimpleNamespace(_module=SimpleNamespace(
        arena_rows_native_call=len, mode_metadata_native_call=len,
        params_metadata_native_call=len, public_attribute_generic_slot_native_call=len,
        classical_attribute_descriptor=standard_getattribute,
        full_reset_params_native_call=len))
    backend = ModuleType('mojolearn._backend')
    # The real connector now initializes native mode metadata before the cache
    # routes. Supply that import-time protocol in this inert fixture too.
    backend.default_mode = lambda: 'identical'
    backend._CODE_MODE = {0: 'fast', 1: 'identical'}
    backend.binding = lambda name, mode: SimpleNamespace() if store_binding is None else store_binding
    if backend_fields:
        vars(backend).update(backend_fields)
    modules = {'mojolearn': package, 'mojolearn._arena_io': arena,
               'mojolearn._array': arrays, 'mojolearn._native_classical_bridge': bridge,
               'mojolearn._native_host_owner': tokenizer, 'mojolearn.model_selection': selection,
               'mojolearn._buffer': buffers, 'mojolearn._backend': backend}
    with patch.dict(sys.modules, modules):
        namespace = {'__name__': 'mojolearn._native_arena_rows', '__package__': 'mojolearn'}
        source = ROOT / 'bindings/mojolearn/_native_arena_rows.py'
        exec(compile(source.read_bytes(), str(source), 'exec'), namespace)
        namespace['connect']()
    return arena._ROWS_CONTEXT


class NativeWeakrefConnectionTests(unittest.TestCase):
    def test_cache_upload_refuses_preimport_exception_constructor_replacement(self):
        touched = []
        def function(*args):
            touched.append("function")
        class Foreign(RuntimeError):
            def __new__(cls, *args):
                touched.append("new")
                return super().__new__(cls, *args)
        Foreign.__name__ = "RuntimeError"
        Foreign.__module__ = "builtins"
        class Meta(type):
            def __getattribute__(cls, name):
                touched.append(name)
                return super().__getattribute__(name)
        class ForeignMeta(RuntimeError, metaclass=Meta):
            pass
        # Each replacement is installed before the connector module source
        # executes; this checks actual import setup, not a mocked validator.
        for replacement in (function, Foreign, ForeignMeta, ValueError, int):
            with self.subTest(replacement_type=type(replacement)):
                failure = None
                with patch("builtins.RuntimeError", replacement):
                    try:
                        connect()
                    except TypeError as error:
                        failure = str(error)
                # unittest's traceback clearer itself catches RuntimeError;
                # run that observer only after restoring the poisoned name.
                self.assertEqual(failure, "DeviceCache requires the immutable native RuntimeError builtin")
        self.assertEqual(touched, [])

    def test_cache_supports_retains_native_string_and_exception_entries(self):
        context = connect()
        self.assertIs(context["cache_str_add"], str.__add__)
        self.assertIs(context["cache_import_error"], ImportError)
        self.assertIs(context["cache_error_new"], BaseException.__new__)
        self.assertEqual(context["cache_cpu_error_templates"], ())

    def test_cache_supports_tokenizes_cpu_templates_before_inserting_values(self):
        class Host(ModuleType):
            pass
        class Missing(ModuleType):
            pass
        class NoCpuEntry(AttributeError):
            pass
        def message(module, entry, reason, basename=None):
            return f"{module}.{entry}: {reason}; host {basename or module}"
        context = connect(backend_fields=dict(_HostBinding=Host, _NoGpuBinding=Missing,
                                              NoCpuEntry=NoCpuEntry, _no_cpu_implementation=message))
        values = ("mod\0cache-reason\0", "entry\0cache-module\0", "why\0cache-host\0", "host\0cache-entry\0")
        for index, template in enumerate(context["cache_cpu_error_templates"]):
            actual = "".join(part if type(part) is str else values[part] for part in template)
            expected = message(*values[:3], values[3] if index == 0 else None)
            self.assertEqual(actual, expected)

    def test_cache_supports_refuses_preimport_import_error_replacement(self):
        touched = []
        class Foreign(ImportError):
            def __new__(cls, *args):
                touched.append("new")
                return super().__new__(cls, *args)
        Foreign.__name__ = "ImportError"
        Foreign.__module__ = "builtins"
        for replacement in (Foreign, ValueError, lambda *args: touched.append("function")):
            with self.subTest(replacement_type=type(replacement)):
                failure = None
                with patch("builtins.ImportError", replacement):
                    try:
                        connect()
                    except TypeError as error:
                        failure = str(error)
                self.assertEqual(failure, "DeviceCache requires the immutable native ImportError builtin")
        self.assertEqual(touched, [])

    def test_cache_state_is_native_no_store_builtin_is_connected(self):
        # The cache's store is the x_prep transport entry resolved natively
        # when a DeviceCache is built; the connection reads no put / free /
        # live builtin and keeps no Python counter or entry type table.
        touched = []
        def foreign():
            touched.append("counter")
            return 0
        binding = SimpleNamespace(x_prep_dev_put=len, x_prep_dev_free=abs,
                                  x_prep_dev_live=foreign)
        context = connect(store_binding=binding)
        self.assertEqual(touched, [])
        for name in ('cache_store_routes', 'cache_live_entries', 'cache_object_setattr', 'cache_runtime_error',
                     'cache_counter_types', 'cache_entry_types', 'cache_key_descriptor', 'cache_key_function',
                     'cache_local_getattribute', 'cache_hash_types'):
            self.assertNotIn(name, context)

    def test_cache_scope_and_resident_slots_are_connected(self):
        context = connect()
        self.assertIs(context['cache_class'], Cache)
        self.assertIs(context['cache_scope_class'], Scope)
        self.assertIs(context['cache_resident_class'], ResidentScope)
        for name, cls, slot in (('cache_owner', Cache, '_owner'), ('cache_scope_owner', Scope, '_owner'),
                                ('cache_resident_scope', ResidentScope, '_scope'),
                                ('arena_resident_owner', Resident, '_owner'), ('maxabs_rows_owner', Rows, '_owner')):
            self.assertIs(type(vars(cls)[slot]), MemberDescriptorType)
            if name != 'maxabs_rows_owner':
                self.assertIs(context[name + '_get'].__self__, vars(cls)[slot])
            self.assertIs(context[name + '_set'].__self__, vars(cls)[slot])
        self.assertIs(context['maxabs_rows_owner'].__self__, vars(Rows)['_owner'])
        self.assertIs(context['cache_resident_floor_get'].__self__, vars(ResidentScope)['min_words'])

    def test_cache_lookup_retains_key_and_scalar_metadata_without_calling_it(self):
        context = connect()
        self.assertEqual(context['cache_integer_types'],
                         (type(None), bool, int, float, complex, str, bytes, bytearray, list, tuple, dict, set, frozenset))
        self.assertIs(context['cache_scalar_context']['modules'], sys.modules)
        self.assertIs(context['cache_deprecation_warning'], DeprecationWarning)
        self.assertEqual(context['cache_primitive_bases'], (int, float, complex, str, bytes, bytearray))
        self.assertEqual(context['cache_type_flags'](Cache), Cache.__flags__)

    def test_cache_statistics_retain_native_attribute_and_thread_local_entries(self):
        context = connect()
        self.assertIs(context['cache_object_getattribute'], object.__getattribute__)
        self.assertIs(context['cache_namespace_class'], SimpleNamespace)
        self.assertIs(context['cache_namespace_getattribute'], SimpleNamespace.__getattribute__)
        self.assertIs(context['cache_member_type'], MemberDescriptorType)
        self.assertIs(context['cache_local_type'], type(threading.local()))

    def test_owner_release_retains_native_constructor_and_scalar_identities(self):
        context = connect()
        expected = dict(type=type, object=object, list=list, tuple=tuple, dict=dict,
                        str=str, bytes=bytes, bytearray=bytearray, bool=bool,
                        int=int, float=float, complex=complex, memoryview=memoryview)
        self.assertEqual(context['owner_native_types'], expected)
        for name, native_type in expected.items():
            self.assertIs(context['owner_native_types'][name], native_type)

    def test_native_resident_entries_are_connected_without_calling_python_take(self):
        context = connect()
        self.assertIs(context['arena_resident_take'], Resident.take)
        # The fold store (put / take_rows / free) is the model-selection
        # helper table's native entry: no store builtin is connected.
        self.assertIs(context['arena_cast'], len)
        for name in ('arena_msel_put', 'arena_msel_free', 'arena_msel_take_rows', 'arena_resident_dict',
                     'maxabs_rows_dict'):
            self.assertNotIn(name, context)
        self.assertIs(type(context['arena_half_copy_canonical']), bool)

    def test_python_resident_entry_is_refused_before_invocation(self):
        calls = []
        def forbidden(*args):
            calls.append(True)
        with self.assertRaisesRegex(TypeError, 'DeviceRows requires its compiled'):
            connect(forbidden)
        self.assertEqual(calls, [])

    def test_real_native_callback_member_is_admitted(self):
        descriptor = vars(weakref.ReferenceType)['__callback__']
        self.assertIs(type(descriptor), MemberDescriptorType)
        context = connect()
        key = 'owner_weakref_callback' if 'owner_weakref_callback' in context else 'arena_weakref_callback'
        self.assertIs(context[key], descriptor)

    def test_python_callback_property_is_refused_without_invocation(self):
        calls = []
        class Foreign:
            __callback__ = property(lambda unused: calls.append('property'))
        with patch.object(weakref, 'ReferenceType', Foreign):
            with self.assertRaisesRegex(TypeError, 'native weak-reference callback descriptor'):
                connect()
        self.assertEqual(calls, [])

    def test_foreign_native_member_is_refused(self):
        class Foreign:
            __callback__ = Array.shape
        with patch.object(weakref, 'ReferenceType', Foreign):
            with self.assertRaisesRegex(TypeError, 'native weak-reference callback descriptor'):
                connect()

    def test_python_weakref_inspection_is_refused_without_invocation(self):
        calls = []
        def foreign(*args):
            calls.append('getweakrefs')
        with patch.object(weakref, 'getweakrefs', foreign):
            with self.assertRaisesRegex(TypeError, 'native weak-reference inspection'):
                connect()
        self.assertEqual(calls, [])


if __name__ == '__main__':
    unittest.main()
