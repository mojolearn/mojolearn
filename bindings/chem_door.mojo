# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The doors of the chem family's public operations (lane nf-chem, 2026-12-01), reached from the family's entry
(bindings/chem_family_door.mojo). Each is UNPACK, RUN, PACK:

UNPACK: the molecules (one SMILES str, a list or tuple of SMILES str, or a molecular graph record as `read_smiles`
returns it: any object with the ten graph arrays, read once by name and admitted as int32 arrays, checked
molecule by molecule in Mojo), the parameters (integers by `operator.index`, bool refused; names refused by name),
the `device` and from it the image of the call. SMILES text is read in RUN on the host cores (chem/smiles.mojo):
reading text is input conversion; the graph it gives is then the call's input on either column.
RUN: one request (chem/run.mojo) on the host cores or the GPU image's typed table `chem_native_api_v1`, with the GIL released (Butina and
MaxMin too: chem/select.mojo).
PACK: the Arrays (and, for `read_smiles`, a `types.SimpleNamespace` record of them; for Butina, a tuple of tuples).
No module state.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules, native_loaded_module
from bindings.py_balanced import py_call, py_type, py_get, py_setitem
from bindings.family_common_unpack import family_str
from bindings.py_attr import py_attr
from bindings.family_common_pack import family_array, family_call_kw
from bindings.classical_arrays_door import classical_address
from bindings.admitted_input_unpack import admit_typed, classical_view
from bindings.fingerprint_input_unpack import fp_input
from bindings.boundary_read_door import read_str
from providers.python.function_device_boundary_door import function_device_admit
from core.function_device import FunctionDevice
from neighbors.fp_run import fp_metric_word
from x_neighbors.fp_cells import IP
from chem.graph import GL
from chem.scan import LP
from chem.chem_host import MolBatch, host_check, host_read_smiles
from chem.run import ChemRequest, RUN_MORGAN, RUN_PATH, RUN_DESC, RUN_BUTINA, RUN_MAXMIN, run_request_host
from chem.descriptors import DESC_COUNT, desc_name
from chem.native_abi import CHEM_NATIVE_ABI, CHEM_NATIVE_COUNT, CHEM_OP_DEVICE_RUN
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from chem.select import maxmin_seed_picks
from chem.door_run import (
    chem_check_radius, chem_check_fp_size, chem_check_paths, chem_check_unsupported, chem_check_thresh,
    chem_check_pick_size, chem_check_first_pick, chem_check_first_count, chem_check_seed,
    chem_maxmin_check_found, chem_descriptor_column, chem_descriptor_select, chem_picks_widen,
)

#: Which operations have a device implementation (the `device` rule, core/function_device.mojo).
comptime _CHEM_FP_HAS_GPU = True
# Butina and MaxMin run on both columns (lane cov-nf-d, 2026-12-01): chem/select.mojo's parallel forms (the Butina
# independent set in rounds, the MaxMin picks as per-point updates and a block arg-max), one body per step.
comptime _CHEM_SELECT_HAS_GPU = True

#: The ten arrays of a molecular graph record, in the packed order of chem/graph.mojo.
comptime _GRAPH_FIELDS = 10


def _field_name(k: Int) -> String:
    if k == 0:
        return "atom_ptr"
    if k == 1:
        return "atomic_num"
    if k == 2:
        return "formal_charge"
    if k == 3:
        return "is_aromatic"
    if k == 4:
        return "num_hs"
    if k == 5:
        return "isotope"
    if k == 6:
        return "bond_ptr"
    if k == 7:
        return "bond_begin"
    if k == 8:
        return "bond_end"
    return "bond_type"


@always_inline
def _field_offset(l: GL, k: Int) -> Int:
    if k == 0:
        return l.atom_ptr()
    if k == 1:
        return l.z()
    if k == 2:
        return l.chg()
    if k == 3:
        return l.arom()
    if k == 4:
        return l.hs()
    if k == 5:
        return l.iso()
    if k == 6:
        return l.bond_ptr()
    if k == 7:
        return l.bb()
    if k == 8:
        return l.be()
    return l.bt()


@always_inline
def _field_length(l: GL, k: Int) -> Int:
    if k == 0 or k == 6:
        return l.m + 1
    if k >= 7:
        return l.b
    return l.a


def _addr(array: PythonObject) raises -> Int:
    return Int(py=classical_address(array))


def _int(value: PythonObject, who: String, name: String, b: PythonObject) raises -> Int:
    """An integer argument: `operator.index(value)`; a bool is refused."""
    if py_type(value) is b.bool:
        raise Error("TypeError: " + who + ": " + name + " must be an integer, got a bool")
    return Int(py=py_call(native_loaded_module("operator").index, value))


def _flag(value: PythonObject, who: String, name: String, b: PythonObject) raises -> Bool:
    """A bool argument (True / False, or 0 / 1)."""
    if py_type(value) is b.bool:
        return Bool(py=value)
    var v = _int(value, who, name, b)
    if v != 0 and v != 1:
        raise Error("TypeError: " + who + ": " + name + " must be True or False")
    return v == 1


def _image(device: FunctionDevice, context: PythonObject, who: String, b: PythonObject) raises -> PythonObject:
    """The image that runs a device-capable call, decided once per call from the admitted device: None for the host
    column (an explicit device="cpu" beside a GPU set, or a CPU-only installation), else the GPU image `_mojolearn_chem`
    connected at import (python/mojolearn/_chem_door.py). A GPU installation whose chem GPU image did not load refuses
    in words; the call never runs the host column in its place."""
    if device.host_beside:
        return PythonObject(None)
    var image = py_get(context, PythonObject("chem_gpu_image"), PythonObject(None))
    if image is None:
        return image
    if py_type(image) is b.str:
        raise Error("ImportError: " + who + " needs the compiled GPU binding _mojolearn_chem: " + String(image))
    return image


def _run(image: PythonObject, r: ChemRequest) raises:
    """RUN of a request: on the host cores with the GIL released, or the GPU image's typed table (`chem_native_api_v1`,
    operation 0, chem/native_entry.mojo) with the GIL released, connected once per process (a hit is one entry read
    and one identity compare); its refusal propagates in its own words. Lane typed-core-L8 wave 4g: was the by-name
    `chem_run` export called with two boxed integers, which returned its error text."""
    if image is None:
        var failure = String("")
        with GILReleased(Python()):
            try:
                run_request_host(r)
            except error:
                failure = String(error)
        if failure != "":
            raise Error(failure)
        return
    var words = r.write()
    var provider = neural_descriptor_connect_once(image, "chem_native_api_v1", String(CHEM_NATIVE_ABI), CHEM_NATIVE_COUNT)
    _ = neural_descriptor_execute(provider, CHEM_OP_DEVICE_RUN, [Int(words.unsafe_ptr())], [len(words)],
                                  List[Float64]())
    _ = len(words)  # the words were read in place by the entry above


# ------------------------------------------------------------------ molecules


def _smiles_batch(source: PythonObject, who: String, b: PythonObject) raises -> MolBatch:
    """SMILES text: one str, or a list or tuple of str (each an exact str), read on the host cores."""
    var items = List[PythonObject]()
    if py_type(source) is b.str:
        items.append(source)
    else:
        var n = Int(py=py_call(b.len, source))
        for i in range(n):  # driver-loop: over the caller's strings, once each, to admit them (UNPACK)
            items.append(source[i])
    var m = len(items)
    if m == 0:
        raise Error("ValueError: " + who + ": no molecules were given")
    var text = List[UInt8]()
    var offs = List[Int64](length=m + 1, fill=Int64(0))
    for i in range(m):  # driver-loop: over the caller's strings, one copy of each text (UNPACK)
        var s = read_str(items[i], "smiles")
        for c in s.as_bytes():
            text.append(UInt8(Int(c)))
        offs[i + 1] = Int64(len(text))
    if len(text) == 0:
        text.append(UInt8(0))  # a valid address; every string is empty and is refused by name
    var text_addr = Int(text.unsafe_ptr())
    var offs_addr = Int(offs.unsafe_ptr())
    var failure = String("")
    var batch = MolBatch(List[Int32](), 0, 0, 0)
    with GILReleased(Python()):
        try:
            batch = host_read_smiles(text_addr, offs_addr, m, who)
        except error:
            failure = String(error)
    _ = text^
    _ = offs^
    if failure != "":
        raise Error(failure)
    return batch^


def _graph_batch(source: PythonObject, who: String, context: PythonObject, b: PythonObject) raises -> MolBatch:
    """A molecular graph record: its ten arrays as int32, copied once into the packed graph and checked."""
    var lens = List[Int](length=_GRAPH_FIELDS, fill=0)
    var fields = List[PythonObject]()
    for k in range(_GRAPH_FIELDS):  # driver-loop: over the record's fixed fields
        var value = py_call(b.getattr, source, PythonObject(_field_name(k)), PythonObject(None))
        if value is None:
            raise Error("TypeError: " + who + ": molecules must be SMILES strings or a molecular graph record "
                        + "(read_smiles); the record has no " + _field_name(k))
        fields.append(value)
        lens[k] = Int(py=py_call(b.len, value))
    if lens[0] < 1 or lens[6] != lens[0]:
        raise Error("ValueError: " + who + ": atom_ptr and bond_ptr must have one more entry than molecules")
    var l = GL(lens[0] - 1, lens[1], lens[9])
    if l.m < 1:
        raise Error("ValueError: " + who + ": no molecules were given")
    for k in range(_GRAPH_FIELDS):  # driver-loop: over the record's fixed fields
        if lens[k] != _field_length(l, k):
            raise Error("ValueError: " + who + ": " + _field_name(k) + " has " + String(lens[k]) + " entries, "
                        + "expected " + String(_field_length(l, k)))
    var words = List[Int32](length=l.graph_words(), fill=Int32(0))
    for k in range(_GRAPH_FIELDS):  # driver-loop: over the record's fixed fields
        if lens[k] == 0:
            continue  # no bonds: nothing to admit (an empty array is refused by admission)
        var buf = admit_typed(classical_view(fields[k], context, _field_name(k)), "<i4", 1, _field_name(k), context)
        unsafe_memcpy(dest=words.unsafe_ptr() + _field_offset(l, k),
                      src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=buf.addr), count=lens[k])
        _ = buf^
    var batch = MolBatch(words^, l.m, l.a, l.b)
    var failure = String("")
    var g_addr = batch.address()
    with GILReleased(Python()):
        try:
            host_check(g_addr, l, who)
        except error:
            failure = String(error)
    if failure != "":
        raise Error(failure)
    return batch^


def _molecules(source: PythonObject, who: String, context: PythonObject, b: PythonObject) raises -> MolBatch:
    """UNPACK of the `molecules` argument (module docstring)."""
    if py_type(source) is b.str or py_type(source) is b.list or py_type(source) is b.tuple:
        return _smiles_batch(source, who, b)
    return _graph_batch(source, who, context, b)


def _int32_array(words: List[Int32], start: Int, count: Int, context: PythonObject) raises -> PythonObject:
    var arr = family_array(Python.tuple(count), "<i4", context)
    if count > 0:
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=_addr(arr)),
                      src=words.unsafe_ptr() + start, count=count)
    return arr


# ------------------------------------------------------------------ operations


def chem_read_smiles(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`read_smiles(smiles)`: args = (smiles,)."""
    # CPU ONLY (lane cov-nf-d, 2026-12-01): reading SMILES text is input conversion, done before any device work, on
    # the host cores of every installation (chem/chem_host.mojo host_read_smiles, one molecule per item); the graph
    # it returns is what the device operations upload. Its lane (chem-read) is one-sided, missing its GPU side.
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("read_smiles")
    var batch = _molecules_smiles_only(args[0], who, b)
    var l = batch.layout()
    var keywords = Python.dict()
    py_setitem(keywords, PythonObject("n_molecules"), PythonObject(l.m))
    for k in range(_GRAPH_FIELDS):  # driver-loop: over the record's fixed fields
        py_setitem(keywords, PythonObject(_field_name(k)),
                   _int32_array(batch.words, _field_offset(l, k), _field_length(l, k), context))
    var record = family_call_kw(mods.module("types").SimpleNamespace, keywords)
    _ = batch^
    return record


def _molecules_smiles_only(source: PythonObject, who: String, b: PythonObject) raises -> MolBatch:
    if not (py_type(source) is b.str or py_type(source) is b.list or py_type(source) is b.tuple):
        raise Error("TypeError: " + who + ": smiles must be a str or a list or tuple of str, got "
                    + String(py_type(source).__name__))
    return _smiles_batch(source, who, b)


def _fp_size(value: PythonObject, who: String, b: PythonObject) raises -> Int:
    var f = _int(value, who, "fp_size", b)
    chem_check_fp_size(f, who)  # RUN
    return f


def _fp_out(m: Int, fp_size: Int, count: Bool, context: PythonObject) raises -> PythonObject:
    """The fingerprint output: packed uint8 rows (numpy.packbits order) or uint32 counts."""
    if count:
        return family_array(Python.tuple(m, fp_size), "<u4", context)
    return family_array(Python.tuple(m, fp_size // 8), "<u1", context)


def chem_morgan(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`morgan_fingerprint`: args = (molecules, radius, fp_size, count, include_chirality,
    include_redundant_environments, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("morgan_fingerprint")
    var device = function_device_admit(args[6], who, _CHEM_FP_HAS_GPU, True, context, b)
    var radius = _int(args[1], who, "radius", b)
    chem_check_radius(radius, who)  # RUN
    var fp_size = _fp_size(args[2], who, b)
    var count = _flag(args[3], who, "count", b)
    chem_check_unsupported(_flag(args[4], who, "include_chirality", b), who,
                           "include_chirality=True is not supported (SMILES stereo marks are read and not kept); use include_chirality=False")
    var redundant = _flag(args[5], who, "include_redundant_environments", b)
    var image = _image(device, context, who, b)
    var batch = _molecules(args[0], who, context, b)
    var l = batch.layout()
    var res = _fp_out(l.m, fp_size, count, context)
    var r = ChemRequest(RUN_MORGAN, l, batch.address(), _addr(res), radius, fp_size, 1 if count else 0,
                        1 if redundant else 0)
    _run(image, r)
    _ = batch^
    mods.released()
    return res


def chem_paths(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`path_fingerprint`: args = (molecules, min_path, max_path, fp_size, count, branched_paths, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("path_fingerprint")
    var device = function_device_admit(args[6], who, _CHEM_FP_HAS_GPU, True, context, b)
    var min_path = _int(args[1], who, "min_path", b)
    var max_path = _int(args[2], who, "max_path", b)
    chem_check_paths(min_path, max_path, who)  # RUN
    var fp_size = _fp_size(args[3], who, b)
    var count = _flag(args[4], who, "count", b)
    chem_check_unsupported(_flag(args[5], who, "branched_paths", b), who,
                           "branched_paths=True is not supported; use branched_paths=False (linear paths)")
    var image = _image(device, context, who, b)
    var batch = _molecules(args[0], who, context, b)
    var l = batch.layout()
    var res = _fp_out(l.m, fp_size, count, context)
    var r = ChemRequest(RUN_PATH, l, batch.address(), _addr(res), min_path, max_path, fp_size, 1 if count else 0)
    _run(image, r)
    _ = batch^
    mods.released()
    return res


def chem_descriptor_names() raises -> PythonObject:
    """The column names of `molecular_descriptors`, in order (a tuple of str)."""
    var names = Python.list()
    for k in range(DESC_COUNT):  # driver-loop: over the fixed descriptor columns
        _ = py_call(names.append, PythonObject(desc_name(k)))
    return py_call(builtin_types()[].t_tuple, names)


def chem_descriptors(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`molecular_descriptors`: args = (molecules, names, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("molecular_descriptors")
    var device = function_device_admit(args[2], who, _CHEM_FP_HAS_GPU, True, context, b)
    var cols = List[Int]()
    if args[1] is None:
        for k in range(DESC_COUNT):
            cols.append(k)
    else:
        var names = args[1]
        if py_type(names) is b.str:
            raise Error("TypeError: " + who + ": names must be a list or tuple of descriptor names, not a str")
        var n = Int(py=py_call(b.len, names))
        if n < 1:
            raise Error("ValueError: " + who + ": names is empty")
        for i in range(n):  # driver-loop: over the caller's column names (UNPACK)
            cols.append(chem_descriptor_column(read_str(names[i], "names"), who))  # RUN: the name's column
    var image = _image(device, context, who, b)
    var batch = _molecules(args[0], who, context, b)
    var l = batch.layout()
    var full = family_array(Python.tuple(l.m, DESC_COUNT), "<f4", context)
    var r = ChemRequest(RUN_DESC, l, batch.address(), _addr(full), 0, 0, 0, 0)
    _run(image, r)
    _ = batch^
    mods.released()
    if args[1] is None:
        return full
    # RUN: the requested columns, in the caller's order, into the array PACK returns
    var res = family_array(Python.tuple(l.m, len(cols)), "<f4", context)
    chem_descriptor_select(_addr(full), _addr(res), l.m, cols)
    _ = full^  # src reads full's words: keep it alive past the copy (its only reference is this local)
    return res


def chem_butina(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`butina_clustering`: args = (fingerprints, dist_thresh, reordering, metric, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("butina_clustering")
    var device = function_device_admit(args[4], who, _CHEM_SELECT_HAS_GPU, True, context, b)
    if py_type(args[3]) is not b.str:
        raise Error("TypeError: " + who + ": metric must be a string")
    var metric = fp_metric_word(family_str(py_call(py_attr(args[3], "lower"))), who)
    var thresh = Float64(py=py_call(b.float, args[1]))
    chem_check_thresh(thresh, who)  # RUN
    chem_check_unsupported(_flag(args[2], who, "reordering", b), who,
                           "reordering=True is not supported; use reordering=False")
    var image = _image(device, context, who, b)
    var x = fp_input(args[0], metric, who, "fingerprints", context)
    var n = x.rows
    var t32: List[Float32] = [Float32(thresh)]
    var members = List[Int32](length=max(n, 1), fill=Int32(0))
    var starts = List[Int32](length=n + 2, fill=Int32(0))
    var r = ChemRequest(RUN_BUTINA, GL(n, x.width, metric), x.buf.addr, Int(members.unsafe_ptr()),
                        Int(starts.unsafe_ptr()), Int(t32.unsafe_ptr()), 0, 0)
    _run(image, r)
    _ = x^
    _ = len(t32)
    mods.released()
    b = mods.module("builtins")
    var k = Int(starts[n + 1])
    var clusters = Python.list()
    for c in range(k):  # PACK: one tuple per cluster
        var cm = Python.list()
        for e in range(Int(starts[c]), Int(starts[c + 1])):
            _ = py_call(cm.append, PythonObject(Int(members[e])))
        _ = py_call(clusters.append, py_call(b.tuple, cm))
    return py_call(b.tuple, clusters)


def chem_maxmin(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`maxmin_pick`: args = (fingerprints, pick_size, first_picks, seed, metric, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("maxmin_pick")
    var device = function_device_admit(args[5], who, _CHEM_SELECT_HAS_GPU, True, context, b)
    if py_type(args[4]) is not b.str:
        raise Error("TypeError: " + who + ": metric must be a string")
    var metric = fp_metric_word(family_str(py_call(py_attr(args[4], "lower"))), who)
    var x = fp_input(args[0], metric, who, "fingerprints", context)
    var n = x.rows
    var pick_size = _int(args[1], who, "pick_size", b)
    chem_check_pick_size(pick_size, n, who)  # RUN
    var first = List[Int]()
    if args[2] is not None:
        var k = Int(py=py_call(b.len, args[2]))
        for i in range(k):  # driver-loop: over the caller's first picks (UNPACK)
            var p = _int(args[2][i], who, "first_picks", b)
            chem_check_first_pick(p, n, first, who)  # RUN
            first.append(p)
        chem_check_first_count(len(first), pick_size, who)  # RUN
    var seed = UInt64(0)
    if args[3] is not None:
        seed = chem_check_seed(_int(args[3], who, "seed", b), who)  # RUN
    var image = _image(device, context, who, b)
    var picks = List[Int32](length=max(pick_size, 1), fill=Int32(-1))
    var n_first = maxmin_seed_picks(picks, first, pick_size, seed, n)  # RUN: the starting picks
    var r = ChemRequest(RUN_MAXMIN, GL(n, x.width, metric), x.buf.addr, Int(picks.unsafe_ptr()), pick_size, n_first,
                        0, 0)
    _run(image, r)
    _ = x^
    mods.released()
    chem_maxmin_check_found(picks, pick_size, who)  # RUN
    var k_picks = pick_size
    var res = family_array(Python.tuple(k_picks), "<i8", context)
    chem_picks_widen(picks, _addr(res), k_picks)  # RUN: the int64 words PACK returns
    return res
