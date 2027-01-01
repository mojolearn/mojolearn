# SPDX-License-Identifier: Apache-2.0
"""THE CHEM FUNCTIONS' TYPED ENTRY (lane P3-F6B FN-BAYESCHEM, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4, the
"Ed" families: a host typed entry over the family's RUN): `mojolearn.chem.read_smiles`, `morgan_fingerprint`,
`path_fingerprint`, `molecular_descriptors`, `butina_clustering` and `maxmin_pick`, called by the generic C function
call (core/function_call.mojo) and by every generated adapter. Python-free: it holds the sequence the door holds
between its UNPACK and its PACK (bindings/chem_door.mojo `chem_read_smiles` .. `chem_maxmin`, `_smiles_batch`,
`_fp_out`) and CALLS the family's own bodies (chem/chem_host.mojo `host_read_smiles`, chem/run.mojo's request and
`run_request_host`, chem/door_run.mojo's checks, chem/select.mojo `maxmin_seed_picks`, neighbors/fp_words.mojo
`fp_metric_word` / `fp_shape_check`; the device column's typed table chem/native_entry.mojo `chem_native_v1`), never
a copy. The door keeps its own sequence until the Python pass, which switches it here. `chem.DESCRIPTOR_NAMES` is a
manifest constant (core/schema/constants/constants.json).

ONE ENTRY, BOTH COLUMNS: the request names the column's device entry by address (CHEM_FN_DEVICE_SLOT, the route row's
companion on a GPU column: core/function_rows_f6b.mojo); 0 (the CPU column) runs `run_request_host` on the host
cores. SMILES text is read on the host cores on every column, as the door reads it (input conversion: the graph is
the device run's input). Bits as the door's on the same column.

THE MOLECULES (TEXT, p3-f6b-RESULT.md SHARED NEED S-TEXT): m NUL-ended UTF-8 SMILES strings packed one after another
in t bytes (the TEXT label form of lane W1b: every language copies its strings once into one buffer). The entry
splits them once (one pass over the t bytes, serial by nature: a running offset) into the reader's text and offsets
and refuses a buffer that does not hold exactly m values. The graph-record form of Python's `molecules` (the ten
arrays `read_smiles` returned then; lane parity-large-a, audit-p3-f6b-RESULT.md SN-GRAPH) comes as optional int32
arrays at addresses 16 .. 26 (the chirality last, which a record may leave out; the schema's `part_of` molecules),
read by the door's `_graph_batch` + `host_check` (`_graph`); m is then atom_ptr's length less one (the size call binds it).

THE REQUEST (descriptor; every address borrowed for the call):
  addresses (CHEM_FN_ADDRESSES):
    0 the molecules (TEXT: m values in t bytes) / the fingerprints (n x c, dtype in int 2)
    1 molecular_descriptors' names (TEXT: q values in u bytes; 0 None) / maxmin_pick's first_picks (float64, 0 None)
    2 .. 11 the outputs: read_smiles atom_ptr, atomic_num, formal_charge, is_aromatic, num_hs, isotope, bond_ptr,
      bond_begin, bond_end, bond_type (int32), its chirality at 26; morgan / path: 2 the packed bits (uint8), 3 the counts (uint32 words);
      molecular_descriptors 2 (float32); butina_clustering 2 members, 3 offsets (int64); maxmin_pick 2 picks (int64)
   12 the hidden counts (int64): read_smiles' atoms and bonds; butina_clustering's offsets count
   13 the metric's UTF-8 bytes (butina_clustering, maxmin_pick)
   14 the column's device entry: the address of a `NativeDescriptorCall` (0: the host cores)
   15 the size words (CHEM_FN_SIZE_OP only): one Int64 per shape symbol, in the schema's dims order
  ints (CHEM_FN_INTS): 0 m (or n), 1 t (or c), 2 the fingerprints' dtype (MEMBER_*), 3 .. 7 the operation's
    parameters (morgan: radius, fp_size, count, include_chirality, include_redundant_environments; path: min_path,
    max_path, fp_size, count, branched_paths; butina: RDKit's reordering; maxmin: pick_size, seed (CHEM_FN_NONE: None), -, -,
    the first picks' count), 8 the metric's byte count, 9 .. 11 the output symbols (morgan / path: w = fp_size // 8,
    f = fp_size; molecular_descriptors: q, u, c; maxmin_pick: p, the picks)
  floats (CHEM_FN_FLOATS): 0 butina's dist_thresh
THE RESULT word: read_smiles' molecule count (its `n_molecules`); else 0. A refusal is the door's text.
THE SIZE CALL (SHARED NEED S-SIZE): operation + CHEM_FN_SIZE_OP writes the symbols the inputs do not give, from the
packed words only: morgan / path w and f (0 for an fp_size the call will refuse: nothing large is allocated before
the refusal), molecular_descriptors c (q with names, else DESC_COUNT), maxmin_pick p (pick_size, 0 for a size the
call will refuse).
Module state: none (a second binary compiling this file holds nothing).
"""
from std.memory import unsafe_memcpy
from core.native_string import unsafe_string_from_utf8_cstr
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.member_convert import member_convert
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.host_parallel import host_parallelize
from core.host_ran import function_ran_on_cpu  # lane w930: read_smiles says where it ran
from x_neighbors.fp_cells import FP_TANIMOTO, FP_MINMAX
from neighbors.fp_words import fp_metric_word, fp_shape_check  # untangle-series-stats: the words' leaf, not the run
from chem.graph import GL
from chem.chem_host import MolBatch, host_read_smiles, host_check
from chem.run import MORGAN_CHIRAL, MORGAN_REDUNDANT
from chem.run import CHEM_LENT_COUNTS, CHEM_LENT_NONE, CHEM_LENT_WORDS
from chem.run import ChemRequest, RUN_MORGAN, RUN_PATH, RUN_DESC, RUN_BUTINA, RUN_MAXMIN, run_request_host
from chem.native_abi import CHEM_OP_DEVICE_RUN
from chem.descriptors import DESC_COUNT
from chem.select import maxmin_seed_picks
from chem.door_run import (
    chem_check_radius, chem_check_fp_size, chem_check_paths, chem_check_unsupported, chem_check_thresh,
    chem_check_pick_size, chem_check_first_pick, chem_check_first_count, chem_check_seed,
    chem_maxmin_check_found, chem_descriptor_column, chem_descriptor_select, chem_picks_widen,
)

comptime CHEM_FN_ABI = "mojolearn.chem.functions.v1"
comptime CHEM_FN_READ_SMILES = 0
comptime CHEM_FN_MORGAN = 1
comptime CHEM_FN_PATHS = 2
comptime CHEM_FN_DESCRIPTORS = 3
comptime CHEM_FN_BUTINA = 4
comptime CHEM_FN_MAXMIN = 5
comptime CHEM_FN_OPERATION_COUNT = 6
comptime CHEM_FN_ADDRESSES = 27
comptime CHEM_FN_INTS = 15
comptime CHEM_FN_FLOATS = 1
comptime CHEM_FN_COUNTS_SLOT = 12
comptime CHEM_FN_METRIC_SLOT = 13
comptime CHEM_FN_DEVICE_SLOT = 14
comptime CHEM_FN_SIZES_SLOT = 15
#: THE GRAPH RECORD FORM of `molecules` (lane parity-large-a, G05; origin/main bindings/chem_door.mojo `_graph_batch`
#: :204-242): read_smiles' ten int32 arrays in its field order (atom_ptr, atomic_num, formal_charge, is_aromatic,
#: num_hs, isotope, bond_ptr, bond_begin, bond_end, bond_type) at addresses 16 .. 25, their lengths the ints 12
#: (atom_ptr's and bond_ptr's: molecules + 1), 13 (the atoms) and 14 (the bonds); then chirality (int 13's length) at
#: address 26, which a record may leave out. read_smiles writes its chirality at address 26 too
comptime CHEM_FN_GRAPH_SLOT = 16
comptime CHEM_FN_GRAPH_FIELDS = 11
comptime CHEM_FN_GRAPH_CHIRALITY = 10
comptime CHEM_FN_GRAPH_PTR_INT = 12
comptime CHEM_FN_GRAPH_ATOMS_INT = 13
comptime CHEM_FN_GRAPH_BONDS_INT = 14
#: SHARED NEED S-SIZE (p3-f6b-RESULT.md): `operation + CHEM_FN_SIZE_OP` is the size call; equal to
#: core/function_call.mojo FUNCTION_SIZE_OPERATION once the shared need lands.
comptime CHEM_FN_SIZE_OP = 16777216
#: maxmin_pick's seed None (the schema packs it as the int's "none")
comptime CHEM_FN_NONE = -9223372036854775808
#: the size words' order (the schema's dims): morgan / path m t w f; molecular_descriptors m t q u c
comptime _FP_W = 2
comptime _FP_F = 3
comptime _DESC_Q = 2
comptime _DESC_C = 4
#: maxmin_pick n c p
comptime _PICK_N = 0
comptime _PICK_P = 2
#: rows a task of the uint8 -> float32 widening of MinMax counts (a cost rule over the row count: 64 rows of a
#: fingerprint's columns outweigh a pool hop)
comptime _U8_ROWS = 64

#: The operation list GEN reads (code, public name, the parameter the float word carries).
comptime CHEM_FN_OPERATIONS = "0 read_smiles -;1 morgan_fingerprint -;2 path_fingerprint -;3 molecular_descriptors -;4 butina_clustering dist_thresh;5 maxmin_pick -"

comptime _API = MutPointer[Int, MutUntrackedOrigin]
comptime _BYTES = MutPointer[UInt8, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def _who(op: Int) -> String:
    """The refusal's caller words, the door's (`who` of each chem_* door)."""
    if op == CHEM_FN_READ_SMILES:
        return String("read_smiles")
    if op == CHEM_FN_MORGAN:
        return String("morgan_fingerprint")
    if op == CHEM_FN_PATHS:
        return String("path_fingerprint")
    if op == CHEM_FN_DESCRIPTORS:
        return String("molecular_descriptors")
    if op == CHEM_FN_BUTINA:
        return String("butina_clustering")
    return String("maxmin_pick")


struct _Text(Movable):
    """m NUL-ended values split once into the reader's form: their bytes end to end and m + 1 offsets."""
    var bytes: List[UInt8]
    var offs: List[Int64]

    def __init__(out self, var bytes: List[UInt8], var offs: List[Int64]):
        self.bytes = bytes^
        self.offs = offs^

    def value(self, i: Int) -> String:
        """Value i as a String (a name: lookups and refusals only)."""
        var lo = Int(self.offs[i])
        return _utf8(Int(self.bytes.unsafe_ptr()) + lo, Int(self.offs[i + 1]) - lo)


def _utf8(address: Int, count: Int) -> String:
    """`count` UTF-8 bytes at `address` as a String (one copy with its NUL; a name, never data)."""
    var held = List[UInt8](capacity=count + 1)
    var src = _BYTES(unsafe_from_address=address)
    for i in range(count):  # small-loop(a name's bytes)
        held.append(src[unsafe_offset=i])
    held.append(UInt8(0))
    var text = unsafe_string_from_utf8_cstr(held.unsafe_ptr())
    _ = len(held)
    return text^


def _split(address: Int, m: Int, t: Int, who: String, name: String) raises -> _Text:
    """A TEXT argument (module note): exactly m NUL-ended values in t bytes, the last byte a NUL; else refused in
    words naming the C form. One pass over the bytes (serial by nature: a running offset); the copy is the reader's
    input, as the door's one copy of each string."""
    var src = _BYTES(unsafe_from_address=address)
    var bytes = List[UInt8](capacity=max(t - m, 1))
    var offs = List[Int64](length=m + 1, fill=Int64(0))
    var k = 0
    for i in range(t):  # the bytes once (input conversion)
        var c = src[unsafe_offset=i]
        if c == 0:
            k += 1
            if k > m:
                break
            offs[k] = Int64(len(bytes))
        else:
            bytes.append(c)
    if k != m or (t > 0 and src[unsafe_offset=t - 1] != 0) or (t == 0 and m > 0):
        raise Error("ValueError: mojolearn core C API: " + who + "(): " + name + " is a TEXT array of " + String(m)
                    + " NUL-ended UTF-8 values in its " + String(t) + " bytes; the buffer holds "
                    + String(k if k <= m else m + 1) + (" or more" if k > m else "") + " values")
    if len(bytes) == 0:
        bytes.append(UInt8(0))  # a valid address; every string is empty and is refused by the reader by name
    return _Text(bytes^, offs^)


def _smiles(a: _API, q: _API, who: String, name: String) raises -> MolBatch:
    """The door's `_smiles_batch` over a TEXT argument: no molecules refused, then the SMILES read on the host cores
    (chem/chem_host.mojo `host_read_smiles`)."""
    var m = q[unsafe_offset=0]
    if m == 0:
        raise Error("ValueError: " + who + ": no molecules were given")
    var text = _split(a[unsafe_offset=0], m, q[unsafe_offset=1], who, name)
    var batch = host_read_smiles(Int(text.bytes.unsafe_ptr()), Int(text.offs.unsafe_ptr()), m, who)
    _ = len(text.bytes)  # read in place by the reader above
    _ = len(text.offs)
    return batch^


def _graph_given(a: _API, q: _API) -> Bool:
    """The call gives `molecules` as the graph record's arrays (its atom_ptr lent, or its length bound)."""
    return a[unsafe_offset=CHEM_FN_GRAPH_SLOT] != 0 or q[unsafe_offset=CHEM_FN_GRAPH_PTR_INT] > 0


def _graph(a: _API, q: _API, who: String) raises -> MolBatch:
    """The door's `_graph_batch` (module note, CHEM_FN_GRAPH_SLOT) over the record's lent int32 arrays: atom_ptr and
    bond_ptr one more entry than molecules, at least one molecule, each field copied once into the packed graph in
    the reader's layout (chem/graph.mojo GL), then `host_check` molecule by molecule on the host cores, its lowest
    refused molecule raising in the door's words. Each array's length is its shape symbol's (the generic call checks
    the lent arrays against them)."""
    var ptrs = q[unsafe_offset=CHEM_FN_GRAPH_PTR_INT]
    if ptrs < 1:
        raise Error("ValueError: " + who + ": atom_ptr and bond_ptr must have one more entry than molecules")
    var l = GL(ptrs - 1, q[unsafe_offset=CHEM_FN_GRAPH_ATOMS_INT], q[unsafe_offset=CHEM_FN_GRAPH_BONDS_INT])
    if l.m < 1:
        raise Error("ValueError: " + who + ": no molecules were given")
    var words = List[Int32](length=max(l.graph_words(), 1), fill=Int32(0))
    var starts: List[Int] = [l.atom_ptr(), l.z(), l.chg(), l.arom(), l.hs(), l.iso(), l.bond_ptr(), l.bb(), l.be(),
                             l.bt(), l.chi()]
    for k in range(CHEM_FN_GRAPH_FIELDS):  # driver-loop: over the record's fixed fields (one copy each)
        var count = _field_count(l, k)
        if count == 0:
            continue  # no bonds: nothing lent (the door admitted no empty array)
        var src = a[unsafe_offset=CHEM_FN_GRAPH_SLOT + k]
        if src == 0 and k == CHEM_FN_GRAPH_CHIRALITY:
            continue  # a record without it: no atom has a handedness (the words are 0)
        if src == 0:
            raise Error("TypeError: " + who + ": molecules must be SMILES strings or a molecular graph record "
                        + "(read_smiles); the record has no " + _graph_field(k))
        unsafe_memcpy(dest=words.unsafe_ptr().unsafe_offset(starts[k]), src=_I32P(unsafe_from_address=src), count=count)
    var batch = MolBatch(words^, l.m, l.a, l.b)
    host_check(batch.address(), l, who)
    return batch^


def _field_count(l: GL, k: Int) -> Int:
    """The entries of the record's field k: molecules + 1, bonds or atoms."""
    if k == 0 or k == 6:
        return l.m + 1
    return l.b if k >= 7 and k != CHEM_FN_GRAPH_CHIRALITY else l.a


def _graph_field(k: Int) -> String:
    """The record's field k by name (the door's `_field_name`; refusal words only)."""
    var names: List[String] = [String("atom_ptr"), String("atomic_num"), String("formal_charge"),
                               String("is_aromatic"), String("num_hs"), String("isotope"), String("bond_ptr"),
                               String("bond_begin"), String("bond_end"), String("bond_type"), String("chirality")]
    return names[k].copy()


def _molecules(a: _API, q: _API, who: String) raises -> MolBatch:
    """UNPACK of `molecules` (the door's `_molecules`): SMILES text, or the graph record's arrays; both refused."""
    if _graph_given(a, q):
        if a[unsafe_offset=0] != 0:
            raise Error("TypeError: mojolearn core C API: " + who + "(): molecules is SMILES text or a molecular graph "
                        + "record's arrays, not both")
        return _graph(a, q, who)
    return _smiles(a, q, who, "molecules")


def _run(device: Int, r: ChemRequest) raises:
    """RUN of a request on this library's column (the door's `_run`): `run_request_host` on the host cores when no
    device entry is named, else operation CHEM_OP_DEVICE_RUN of the column's device entry over the same words."""
    if device == 0:
        run_request_host(r)
        return
    var words = r.write()
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=device)[unsafe_offset=0]
    _ = native_descriptor_call(call, CHEM_OP_DEVICE_RUN, [Int(words.unsafe_ptr())], [len(words)], List[Float64]())
    _ = len(words)  # read in place by the device entry above


def _check_out(cond: Bool, what: String) raises:
    if not cond:
        raise Error("RuntimeError: chem function entry: " + what + " (the request layout differs)")


# ---------------------------------------------------------------- read_smiles


def _field_out(k: Int) -> Int:
    """The address of read_smiles' output of the record's field k."""
    return 2 + k if k != CHEM_FN_GRAPH_CHIRALITY else CHEM_FN_GRAPH_SLOT + k


def _read_smiles(a: _API, q: _API) raises -> Int:
    """`read_smiles`: the graph's eleven arrays into the outputs (the door's PACK of the record's fields)."""
    var who = String("read_smiles")
    var batch = _smiles(a, q, who, "smiles")
    var l = batch.layout()
    var t = q[unsafe_offset=1]
    _check_out(l.a <= t and l.b <= t, "the graph's atoms or bonds exceed the outputs' bound")
    for k in range(CHEM_FN_GRAPH_FIELDS):  # small-loop(the record's fields)
        _check_out(a[unsafe_offset=_field_out(k)] != 0, "an output of read_smiles has no buffer")
    var src = batch.words.unsafe_ptr()
    var starts = List[Int](capacity=CHEM_FN_GRAPH_FIELDS)
    starts.append(l.atom_ptr())
    starts.append(l.z())
    starts.append(l.chg())
    starts.append(l.arom())
    starts.append(l.hs())
    starts.append(l.iso())
    starts.append(l.bond_ptr())
    starts.append(l.bb())
    starts.append(l.be())
    starts.append(l.bt())
    starts.append(l.chi())
    for k in range(CHEM_FN_GRAPH_FIELDS):  # small-loop(the record's fields: one copy each)
        var count = _field_count(l, k)
        if count > 0:
            unsafe_memcpy(dest=_I32P(unsafe_from_address=a[unsafe_offset=_field_out(k)]), src=src.unsafe_offset(starts[k]), count=count)
    _check_out(a[unsafe_offset=CHEM_FN_COUNTS_SLOT] != 0, "read_smiles names no count words")
    var counts = _I64P(unsafe_from_address=a[unsafe_offset=CHEM_FN_COUNTS_SLOT])
    counts[unsafe_offset=0] = Int64(l.a)
    counts[unsafe_offset=1] = Int64(l.b)
    _ = len(batch.words)
    return l.m


# ---------------------------------------------------------------- fingerprints


def _fp_size_ok(f: Int) -> Bool:
    """chem/door_run.mojo `chem_check_fp_size`'s rule, as a predicate for the size call only (the call itself raises
    through `chem_check_fp_size`)."""
    return f >= 8 and f % 8 == 0 and f <= (1 << 24)


def _fp_out(a: _API, q: _API, fp_size: Int, count: Bool) raises -> Int:
    """The fingerprint output the door's `_fp_out` makes: packed uint8 rows (address 2) or uint32 counts (3)."""
    _check_out(q[unsafe_offset=9] == fp_size // 8 and q[unsafe_offset=10] == fp_size, "the fingerprint outputs are not sized by fp_size")
    var dst = a[unsafe_offset=3] if count else a[unsafe_offset=2]
    _check_out(dst != 0, "the fingerprint output has no buffer")
    return dst


def _morgan(a: _API, q: _API) raises:
    """`morgan_fingerprint` in the door's order (bindings/chem_door.mojo:308-331)."""
    var who = String("morgan_fingerprint")
    var radius = q[unsafe_offset=3]
    chem_check_radius(radius, who)
    var fp_size = q[unsafe_offset=4]
    chem_check_fp_size(fp_size, who)
    var count = q[unsafe_offset=5] != 0
    var chiral = q[unsafe_offset=6]
    var redundant = q[unsafe_offset=7]
    var batch = _molecules(a, q, who)
    var l = batch.layout()
    var dst = _fp_out(a, q, fp_size, count)
    _run(a[unsafe_offset=CHEM_FN_DEVICE_SLOT], ChemRequest(RUN_MORGAN, l, batch.address(), dst, radius, fp_size,
                                             1 if count else 0, (MORGAN_REDUNDANT if redundant != 0 else 0)
                                             + (MORGAN_CHIRAL if chiral != 0 else 0)))
    _ = len(batch.words)


def _paths(a: _API, q: _API) raises:
    """`path_fingerprint` in the door's order (bindings/chem_door.mojo:334-355)."""
    var who = String("path_fingerprint")
    var min_path = q[unsafe_offset=3]
    var max_path = q[unsafe_offset=4]
    chem_check_paths(min_path, max_path, who)
    var fp_size = q[unsafe_offset=5]
    chem_check_fp_size(fp_size, who)
    var count = q[unsafe_offset=6] != 0
    chem_check_unsupported(q[unsafe_offset=7] != 0, who, "branched_paths=True is not supported: its reference (RDKit's fingerprint) publishes no specification of how a branched subgraph is turned into a bit; use branched_paths=False (linear paths)")
    var batch = _molecules(a, q, who)
    var l = batch.layout()
    var dst = _fp_out(a, q, fp_size, count)
    _run(a[unsafe_offset=CHEM_FN_DEVICE_SLOT], ChemRequest(RUN_PATH, l, batch.address(), dst, min_path, max_path, fp_size,
                                             1 if count else 0))
    _ = len(batch.words)


# ---------------------------------------------------------------- descriptors


def _descriptors(a: _API, q: _API) raises:
    """`molecular_descriptors` in the door's order (bindings/chem_door.mojo:366-399): the names' columns, the
    molecules, the full block on the column, the requested columns in the caller's order."""
    var who = String("molecular_descriptors")
    var cols = List[Int]()
    if a[unsafe_offset=1] == 0:
        for k in range(DESC_COUNT):  # small-loop(the fixed descriptor columns)
            cols.append(k)
    else:
        var count = q[unsafe_offset=9]
        if count < 1:
            raise Error("ValueError: " + who + ": names is empty")
        var names = _split(a[unsafe_offset=1], count, q[unsafe_offset=10], who, "names")
        for i in range(count):  # small-loop(the caller's column names)
            cols.append(chem_descriptor_column(names.value(i), who))
    var batch = _molecules(a, q, who)
    var l = batch.layout()
    _check_out(q[unsafe_offset=11] == len(cols) and a[unsafe_offset=2] != 0, "the descriptor output is not sized by the names")
    if a[unsafe_offset=1] == 0:
        _run(a[unsafe_offset=CHEM_FN_DEVICE_SLOT], ChemRequest(RUN_DESC, l, batch.address(), a[unsafe_offset=2], 0, 0, 0, 0))
        _ = len(batch.words)
        return
    var full = List[Float32](length=max(l.m * DESC_COUNT, 1), fill=Float32(0.0))
    _run(a[unsafe_offset=CHEM_FN_DEVICE_SLOT], ChemRequest(RUN_DESC, l, batch.address(), Int(full.unsafe_ptr()), 0, 0, 0, 0))
    _ = len(batch.words)
    chem_descriptor_select(Int(full.unsafe_ptr()), a[unsafe_offset=2], l.m, cols)
    _ = len(full)  # src reads full's words: keep it alive past the copy


# ---------------------------------------------------------------- Butina and MaxMin


struct _Prints(Movable):
    """The admitted fingerprints (the door's `fp_input`): their words' address, rows and width (packed bytes per row
    for Tanimoto, features for MinMax), and the float32 counts the entry made when MinMax was given other words."""
    var address: Int
    var rows: Int
    var width: Int
    var held: List[Float32]
    #: chem/run.mojo CHEM_LENT_*: where the words at the address lie (lane w923)
    var lent: Int

    def __init__(out self, address: Int, rows: Int, width: Int, var held: List[Float32], lent: Int = CHEM_LENT_NONE):
        self.lent = lent
        self.address = address
        self.rows = rows
        self.width = width
        self.held = held^


def _lower_ascii(var text: String) -> String:
    """str.lower() of a metric name on its ASCII letters (the accepted names are ASCII; another name is refused by
    `fp_metric_word`, printed with its other letters as given: p3-f6b-RESULT.md DOUBTS)."""
    var bytes = text.as_bytes()
    var held = List[UInt8](capacity=len(bytes) + 1)
    for b in bytes:  # small-loop(a metric name's bytes)
        var c = Int(b)
        held.append(UInt8(c + 32 if c >= 65 and c <= 90 else c))
    held.append(UInt8(0))
    var lowered = unsafe_string_from_utf8_cstr(held.unsafe_ptr())
    _ = len(held)
    return lowered^


def _metric(a: _API, q: _API, who: String) raises -> Int:
    """The metric word of the lent metric text (the door: `fp_metric_word(metric.lower())`)."""
    var text = _utf8(a[unsafe_offset=CHEM_FN_METRIC_SLOT], q[unsafe_offset=8]) if a[unsafe_offset=CHEM_FN_METRIC_SLOT] != 0 else String("")
    return fp_metric_word(_lower_ascii(text^), who)


def _prints(a: _API, q: _API, metric: Int, who: String) raises -> _Prints:
    """The door's `fp_input` (bindings/fingerprint_input_unpack.mojo:42-87) over a C array: Tanimoto takes integer
    words as their bytes (uint8, int32, int64; a float array refused in its words), MinMax float32 counts (any other
    dtype converted once, as admit_typed's '<f4')."""
    var n = q[unsafe_offset=0]
    var c = q[unsafe_offset=1]
    var lent = CHEM_LENT_WORDS if on_device(q[unsafe_offset=2]) else CHEM_LENT_NONE  # float32 or int32 words
    var dtype = q[unsafe_offset=2] & ~DEVICE_ARRAY_BIT
    if metric == FP_MINMAX:
        fp_shape_check(who, n, c, "fingerprints")
        if dtype == MEMBER_F32:
            return _Prints(a[unsafe_offset=0], n, c, List[Float32](), lent)
        if lent != CHEM_LENT_NONE:
            return _Prints(a[unsafe_offset=0], n, c, List[Float32](), CHEM_LENT_COUNTS)  # int32 counts converted where they lie
        var held = List[Float32](length=max(n * c, 1), fill=Float32(0.0))
        if dtype == MEMBER_U8:
            # uint8 counts widened once across the host's cores (member_convert takes no uint8), _U8_ROWS rows a task
            var src = _BYTES(unsafe_from_address=a[unsafe_offset=0])
            var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(held.unsafe_ptr()))
            var rows = n
            var width = c

            def task(k: Int) {imm src, imm dst, imm width, imm rows}:
                for i in range(k * _U8_ROWS, min((k + 1) * _U8_ROWS, rows)):  # the task's rows
                    for j in range(width):  # one row's counts
                        dst[unsafe_offset=i * width + j] = Float32(Int(src[unsafe_offset=i * width + j]))

            host_parallelize(task, (rows + _U8_ROWS - 1) // _U8_ROWS, 2 * rows * width)
        else:
            member_convert(a[unsafe_offset=0], dtype, c, Int(held.unsafe_ptr()), MEMBER_F32, n, c, False)
        return _Prints(Int(held.unsafe_ptr()), n, c, held^)
    var item = 1 if dtype == MEMBER_U8 else (4 if dtype == MEMBER_I32 else (8 if dtype == MEMBER_I64 else 0))
    if item == 0:
        raise Error("TypeError: " + who + ": fingerprints must hold bit-packed fingerprints as an integer array "
                    + "(numpy.packbits(bits, axis=1) gives uint8 rows; uint32 or uint64 words also serve) or boolean "
                    + "rows with one column per bit, got an array of kind 'f'")
    fp_shape_check(who, n, c * item, "fingerprints")
    return _Prints(a[unsafe_offset=0], n, c * item, List[Float32](), lent)


def _butina(a: _API, q: _API, f: MutPointer[Float64, MutUntrackedOrigin]) raises:
    """`butina_clustering` in the door's order (bindings/chem_door.mojo:402-435); PACK's tuple of tuples is the
    members (centroid first, clusters in opening order) and the k + 1 offsets of the clusters into them."""
    var who = String("butina_clustering")
    var metric = _metric(a, q, who)
    var thresh = f[unsafe_offset=0]
    chem_check_thresh(thresh, who)
    var reordering = q[unsafe_offset=3]  # RDKit's reordering=True (chem/select.mojo, THE REORDERING SECTION)
    var x = _prints(a, q, metric, who)
    var n = x.rows
    var t32: List[Float32] = [Float32(thresh)]
    var members = List[Int32](length=max(n, 1), fill=Int32(0))
    var starts = List[Int32](length=n + 2, fill=Int32(0))
    _run(a[unsafe_offset=CHEM_FN_DEVICE_SLOT], ChemRequest(RUN_BUTINA, GL(n, x.width, metric), x.address,
                                             Int(members.unsafe_ptr()), Int(starts.unsafe_ptr()),
                                             Int(t32.unsafe_ptr()), 1 if reordering != 0 else 0, x.lent))
    _ = len(x.held)
    _ = len(t32)
    var k = Int(starts[n + 1])
    _check_out(a[unsafe_offset=2] != 0 and a[unsafe_offset=3] != 0 and a[unsafe_offset=CHEM_FN_COUNTS_SLOT] != 0 and k <= n, "the clusters have no buffers")
    chem_picks_widen(members, a[unsafe_offset=2], n)  # the members as int64 words (PACK's ints)
    chem_picks_widen(starts, a[unsafe_offset=3], k + 1)  # the k + 1 offsets: cluster c is members[offsets[c] : offsets[c + 1]]
    _I64P(unsafe_from_address=a[unsafe_offset=CHEM_FN_COUNTS_SLOT])[unsafe_offset=0] = Int64(k + 1)


def _maxmin(a: _API, q: _API) raises:
    """`maxmin_pick` in the door's order (bindings/chem_door.mojo:438-474)."""
    var who = String("maxmin_pick")
    var metric = _metric(a, q, who)
    var x = _prints(a, q, metric, who)
    var n = x.rows
    var pick_size = q[unsafe_offset=3]
    chem_check_pick_size(pick_size, n, who)
    var first = List[Int]()
    if a[unsafe_offset=1] != 0:
        var given = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=1])
        for i in range(q[unsafe_offset=7]):  # small-loop(the caller's first picks)
            var v = given[unsafe_offset=i]
            if not (v == v) or Float64(Int(v)) != v:
                # Python's operator.index of a non-integral number
                raise Error("TypeError: 'float' object cannot be interpreted as an integer")
            var p = Int(v)
            chem_check_first_pick(p, n, first, who)
            first.append(p)
        chem_check_first_count(len(first), pick_size, who)
    var seed = UInt64(0)
    if q[unsafe_offset=4] != CHEM_FN_NONE:
        seed = chem_check_seed(q[unsafe_offset=4], who)
    _check_out(a[unsafe_offset=2] != 0 and q[unsafe_offset=9] == pick_size, "maxmin_pick's picks are not sized by pick_size")
    var picks = List[Int32](length=max(pick_size, 1), fill=Int32(-1))
    var n_first = maxmin_seed_picks(picks, first, pick_size, seed, n)
    _run(a[unsafe_offset=CHEM_FN_DEVICE_SLOT], ChemRequest(RUN_MAXMIN, GL(n, x.width, metric), x.address, Int(picks.unsafe_ptr()),
                                             pick_size, n_first, 0, x.lent))
    _ = len(x.held)
    chem_maxmin_check_found(picks, pick_size, who)
    chem_picks_widen(picks, a[unsafe_offset=2], pick_size)


# ---------------------------------------------------------------- the size call and the entry


def _sizes(op: Int, a: _API, q: _API) raises:
    """THE SIZE CALL (module note): the symbols this entry decides, into the size words at address 15."""
    if not a[unsafe_offset=CHEM_FN_SIZES_SLOT]:
        raise Error("RuntimeError: chem function entry: the size call names no size words")
    var s = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=CHEM_FN_SIZES_SLOT])
    if (op == CHEM_FN_MORGAN or op == CHEM_FN_PATHS or op == CHEM_FN_DESCRIPTORS) and s[unsafe_offset=0] < 1 and (
            q[unsafe_offset=CHEM_FN_GRAPH_PTR_INT] > 0):
        # the graph record form (lane parity-large-a): no SMILES text binds m; the molecules are atom_ptr's entries
        # less one (dims order: m first in each of the three)
        s[unsafe_offset=0] = Int64(q[unsafe_offset=CHEM_FN_GRAPH_PTR_INT] - 1)
    if op == CHEM_FN_MORGAN or op == CHEM_FN_PATHS:
        var fp_size = q[unsafe_offset=4] if op == CHEM_FN_MORGAN else q[unsafe_offset=5]
        var ok = _fp_size_ok(fp_size)
        s[unsafe_offset=_FP_W] = Int64(fp_size // 8 if ok else 0)
        s[unsafe_offset=_FP_F] = Int64(fp_size if ok else 0)
    elif op == CHEM_FN_DESCRIPTORS:
        var names = Int(s[unsafe_offset=_DESC_Q])
        s[unsafe_offset=_DESC_C] = Int64(names if names >= 0 else DESC_COUNT)
    elif op == CHEM_FN_MAXMIN:
        # the picks: pick_size when the call will take it (0 <= pick_size <= n), else 0 (the call refuses it, so
        # nothing is allocated at a caller's out-of-range size first)
        var n = Int(s[unsafe_offset=_PICK_N])
        var pick_size = q[unsafe_offset=3]
        s[unsafe_offset=_PICK_P] = Int64(pick_size if pick_size >= 0 and pick_size <= n else 0)


def chem_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
               result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != CHEM_FN_ADDRESSES or np != CHEM_FN_INTS or nf != CHEM_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: chem function entry: the request layout differs")
        var a = _API(unsafe_from_address=aa)
        var q = _API(unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        var op = operation
        var sizing = op >= CHEM_FN_SIZE_OP
        if sizing:
            op -= CHEM_FN_SIZE_OP
        if op < 0 or op >= CHEM_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown chem function " + String(op))
        var word = 0
        if sizing:
            _sizes(op, a, q)
        else:
            var graph_op = op == CHEM_FN_MORGAN or op == CHEM_FN_PATHS or op == CHEM_FN_DESCRIPTORS
            if not a[unsafe_offset=0] and not (graph_op and _graph_given(a, q)):
                raise Error("RuntimeError: chem function entry: the request layout differs")
            if op == CHEM_FN_READ_SMILES:
                word = function_ran_on_cpu(_read_smiles(a, q))  # (a text read: host code on every device)
            elif op == CHEM_FN_MORGAN:
                _morgan(a, q)
            elif op == CHEM_FN_PATHS:
                _paths(a, q)
            elif op == CHEM_FN_DESCRIPTORS:
                _descriptors(a, q)
            elif op == CHEM_FN_BUTINA:
                _butina(a, q, f)
            else:
                _maxmin(a, q)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
