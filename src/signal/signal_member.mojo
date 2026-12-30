# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SIGNAL FAMILY (60) AS A MEMBER (lane N-SIGSPEC, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1 row
"SIGNAL (new)", 7.1 row N-SIGSPEC): `signal.Pelt` and `signal.WaveletPacket` (bindings/mojolearn/_signal_api.py:987,
:851) as states of the C library made by name (core/schema/signal.json), with no Python object and no table a Python
image publishes. The work is the family's programs (signal/sig_plan.mojo words) run by the route's entry
(`route.entry`: the host image's `signal_host_native_v1` on the CPU column, the device image's `signal_native_v1` on a
GPU column, core/member_route_rows_sigspec.mojo), operation SIGNAL_OP_RUN_WORDS, the request the Python door builds
(bindings/signal_door.mojo `_pelt_predict`, `_wp_decompose`, `_wp_reconstruct`) on the same words. Bits: the same
programs on the same words as the door; a C fit and a Python fit on the same column agree.

KIND 0, Pelt (ruptures' Pelt, cost l2). NEW words (4): [0] 0, [1] model code (0 'l2'), [2] min_size, [3] jump.
  FIT          X the signal, n samples x d features (the door's `_samples64`: a 1-D signal is n x 1), kept as
               float64 (`samples`), READ AS GIVEN (capability `_X_AS_GIVEN`: the core does not cast it): float64
               copied, float32 / int32 / int64 widened, row stride and column-major layout honoured, one pass over
               row tasks (member_convert). fit_output MEMBER_OP_PREDICT is fit_predict(signal, pen): predict below
               on the kept signal, pen its option word [0], the breakpoints its RESULT
  PREDICT      predict(pen): X-less; option word [0] pen (core/schema/signal.json checks it at the call: a real
               number >= 0); the door's refusals (no signal, fewer samples than min_size), one SIG_OP_PELT program
               (its "no segmentation" refusal is the program's, signal/changepoint.mojo `pelt_check`, on either
               column); the breakpoints kept as EXPORT block FAMILY + 1 (int64, 1 x count), the method's RESULT
               (C_LIBRARY_PASS3_SPEC.md 9.1 D9: Python's list of ints, its length known after the call)
  EXPORT       FAMILY (the samples, float64 n x d), FAMILY + 1 (the last breakpoints); IMPORT FAMILY then DONE
KIND 1, WaveletPacket (pywt's WaveletPacket). NEW words (5): [0] 1, [1] the wavelet's code (core/signal_lengths.mojo
  `wavelet_order`), [2] mode (SIG_EXT_*), [3] maxlevel (-1: None, the largest useful), [4] axis (-2 .. 1).
  FIT          X the data (rows x cols float32; Python's constructor takes `data`: the C form gives it to fit, as
               every C state takes its arrays at fit); the axis splits it into outer x n x inner lines (axis -1 / 1:
               each row a signal; -2 / 0: each column); every node to maxlevel, level by level, one SIG_OP_DWT program
               per node (a driver loop over the tree's structure: levels, then nodes), ALL in one RUN, into one
               level-major coefficient block (`coeffs`: level L's 2**L nodes in natural order, each outer x n_L x
               inner words), the data kept (`data`, Python's root node and `data` attribute)
  PREDICT queries, X-less, each a RESULT of export blocks read right after the call:
    WP_GET_LEVEL (FAMILY + 16)  get_level(level, order, decompose): option [0] level, [1] order (0 natural, 1
                                'freq'); FAMILY + 2 the level's nodes, one row each (2**level x node words; natural
                                order: a view of `coeffs`, no copy; 'freq': pywt's Gray-code order, copied once),
                                FAMILY + 3 each row's natural index (int64: the node's path, a = 0, d = 1, its first
                                character the most significant bit)
    WP_NODE (FAMILY + 17)       __getitem__(path): signal/signal_schema.mojo `wp_path_hook`'s words; FAMILY + 4 the
                                node's data (the root '' is `data`), its shape the data's with n_L on the axis
    WP_RECONSTRUCT (FAMILY + 18) reconstruct(update=True): option [0] update (no keyword: True, Python's default);
                                the leaves at maxlevel, one SIG_OP_IDWT program per sibling pair, bottom up, each
                                parent cropped to its level's length (pywt's Node._reconstruct), ALL in one RUN;
                                FAMILY + 5 the signal; with update the state's `data` becomes it (Python sets the
                                tree's and its root node's `data`)
    WP_SET_NODE (FAMILY + 19)   tree[path] = data (lane doors-data D3): the node's coefficients written in place (the
                                root '' the data), so a reconstruct reads the edited leaves; FAMILY + 4 the node after
  EXPORT       FAMILY (data), SCALARS [maxlevel, axis (0 / 1 for rank 2), wavelet order] (lane w22-core: the tree's
               layout words; a state walk of [maxlevel] alone, written before, still imports), FAMILY + 8 (`coeffs`,
               1 x total float32, a view, by name only: the digest's `_coeffs`, rt4r2-rest), and the query blocks
               above. BY INDEX (the state walk): 0 data, 1 SCALARS, 2 FAMILY + 8; IMPORT reads them back (lane
               w19-core, `_wp_import`) and refuses a tree laid out for another axis, wavelet or maxlevel than the
               importing state's (set_params of a fitted state: the new parameters then wait for the next fit, the old
               state keeps its fit, core/member_host_params.mojo; mode and device carry the tree)

A SESSION'S SIGNAL (lane w1178). A fit whose X lies in a hand-off slot copies it on the device into a slot of the
state's own, and a tree's coefficients are a slot too: the programs read and write both where they lie, get_level,
__getitem__ and reconstruct leave their answers in slots, and tree[path] = data lays the caller's numbers over the node's
words there. A block a caller reads as numbers comes home once, at its export. A state restored from blocks is a host one.

ONE STORE, its own process slot `MojolearnSignalMemberStoreV5` (core/member_store.mojo; fixed chunks; a slot never moves once minted, so an
operation runs on its slot without the store's lock, which covers mint, free and the handle lookup). SECOND BINARY:
compiled into the C library only (no Python image imports this file); a second C library in one process names the
same slot and shares the store: a handle is minted with its own generation and index there, and every operation
runs through the plan the state was made with, so two libraries never mix a state's work (the precedent of
spectral/spectral_member.mojo's store, shared by every metrics image).

Cost (AGENTS.md "Care"): a fit copies its X once (the door admits and keeps its own copy too); a tree's programs and
a reconstruction's are built once per call (a driver loop over the tree's nodes, metadata only) and run in ONE entry
call (one RUN, as the door's one job); get_level in natural order copies nothing (the RESULT copy is the C library's
one); nothing per sample in a serial loop. The device-work lock is `member_call`'s, once per operation.
"""
from std.memory import ArcPointer, bitcast, unsafe_memcpy
from core.fold_x_device import fold_x_view
from core.member_abi import MEMBER_DEVICE_X_FIT, MEMBER_HOME_HANDOFF
from core.member_device_io import (
    MemberBlockParts, MemberHanded, MemberHandoff, member_handoff_block, member_handoff_columns, member_handoff_copy,
    member_handoff_input, member_handoff_new, member_handoff_part, member_handoff_route, member_handoff_rows,
    member_identity_columns, member_word_view, member_x_word,
)
from core.member_predict_dst import MemberLeft, member_handoff_placed
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_abi import MEMBER_GIL_FREE
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_HOME_DEVICE,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_OUTPUTS,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_IGNORES_Y, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    MEMBER_EXPORT_OWN, MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported,
)
from core.member_convert import member_convert
from core.cluster_member_words import member_words_take_f32
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from core.member_store import MemberStore
from core.member_walk import walk_take_f32, walk_take_f64  # lane w19-core: the state walk's block copies
from signal.native_abi import SIGNAL_OP_RUN_WORDS
from core.signal_lengths import SIG_EXT_PERIODIZATION, dwt_length, idwt_length, wavelet_taps
from signal.sig_plan import (
    SIG_WORDS, SIG_OP_DWT, SIG_OP_IDWT, SIG_OP_PELT, SIG_ON_ANSWER, SIG_ON_STATE, SIG_ON_X,
)
from signal.wavelets import WaveletFilters, dwt_max_level
from signal.signal_schema import WP_PATH_LEVEL, WP_PATH_INDEX, WP_PATH_TEXT_BYTES, WP_PATH_TEXT_AT

comptime SIGNAL_KIND_PELT = 0
comptime SIGNAL_KIND_WAVELET_PACKET = 1
comptime _PELT_WORDS = 4
comptime _WP_WORDS = 5
comptime _PELT = "Pelt"
comptime _WP = "WaveletPacket"

#: EXPORT blocks (module note)
comptime SIGNAL_BLOCK_SAMPLES = MEMBER_BLOCK_FAMILY          # Pelt: the samples; WaveletPacket: data
comptime SIGNAL_BLOCK_BREAKPOINTS = MEMBER_BLOCK_FAMILY + 1  # Pelt.predict's RESULT
comptime WP_BLOCK_LEVEL = MEMBER_BLOCK_FAMILY + 2            # get_level's nodes
comptime WP_BLOCK_LEVEL_INDEX = MEMBER_BLOCK_FAMILY + 3      # get_level's natural indexes
comptime WP_BLOCK_NODE = MEMBER_BLOCK_FAMILY + 4             # __getitem__'s node
comptime WP_BLOCK_RECONSTRUCTION = MEMBER_BLOCK_FAMILY + 5   # reconstruct's signal
# lane wiring-rows (parity-main G12 W8: origin/main's `_Node` objects' paths, python/mojolearn/_signal_api.py:840):
comptime WP_BLOCK_LEVEL_PATHS = MEMBER_BLOCK_FAMILY + 6       # get_level's node paths, TEXT, in the rows' order
comptime WP_BLOCK_NODE_PATH = MEMBER_BLOCK_FAMILY + 7         # __getitem__'s node path, TEXT
# rt4r2-rest (2026-12-08): the whole level-major coefficient block (`coeffs`, every node of levels 1 .. maxlevel, 1 x
# total float32 words), a view of the slot's own words (no copy), by name only (not in the index/save walk), so the
# core's digest (core/member_digest.mojo) hashes the tree get_level / __getitem__ / reconstruct read
comptime WP_BLOCK_COEFFS = MEMBER_BLOCK_FAMILY + 8
#: the queries (call.block of MEMBER_OP_PREDICT with MEMBER_FAMILY_QUERY; core/schema/signal.json "query")
comptime WP_GET_LEVEL = MEMBER_BLOCK_FAMILY + 16
comptime WP_NODE = MEMBER_BLOCK_FAMILY + 17
comptime WP_RECONSTRUCT = MEMBER_BLOCK_FAMILY + 18
#: lane doors-data D3: `tree[path] = data` (core/schema/signal.json __setitem__): the node's coefficients written in place
comptime WP_SET_NODE = MEMBER_BLOCK_FAMILY + 19
#: __setitem__'s option words: data's matrix header (given, rows, cols) at 0 .. 2, the path hook's words from 3, the
#: data's float32 elements appended after the path's two words (core/member_schema.mojo `_array_pack`)
comptime _WP_SET_PATH_AT = 3
comptime _WP_SET_DATA_AT = 5
#: the largest tree a fit builds: 2**30 coefficient words (Python has no bound: a maxlevel far above the signal's
#: length makes 2**maxlevel nodes until memory runs out; here such a tree is refused in words before any work)
comptime _WP_MAX_WORDS = 1073741824
#: THE "READS X AS GIVEN" CAPABILITY (audit N-SIGSPEC, 2026-12-06; the X twin of audit-p3-m-prep's MEMBER_Y_AS_GIVEN
#: 2^33): a kind whose capability mask carries it gets its X from the core UNCAST (core/member_host_door.mojo
#: `_fit_steps` / `_apply` skip `member_host_cast` of X for it: SHARED NEED X1 of
#: ~/mojolearn-evidence/briefs-20261206/audit-p3-n-sigspec-RESULT.md) and reads X's dtype, stride and layout itself.
#: Pelt opts in: Python admits the signal as float64 (bindings/signal_door.mojo:1985-1997 `_samples64`), so a float32
#: cast before the member could move a breakpoint. The value is core/member_abi.mojo MEMBER_X_AS_GIVEN of that SHARED
#: NEED (2^35); the wiring lane imports MEMBER_X_AS_GIVEN in this constant's place (one line: lane W2-CORE).
from core.member_abi import MEMBER_X_AS_GIVEN
comptime _X_AS_GIVEN = MEMBER_X_AS_GIVEN
#: core/member_host_door.mojo MEMBER_LAYOUT_COLUMN_MAJOR (capi MOJOLEARN_LAYOUT_COLUMN_MAJOR), or-ed into a view's
#: dtype: element (i, j) at i + j * rows (that file is not imported here: it is the host door's, this the member's)
comptime _COLUMN_MAJOR = 256

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _Words = MutPointer[Float64, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


struct SignalMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    # Pelt's settings
    var min_size: Int
    var jump: Int
    # WaveletPacket's settings
    var order: Int
    var mode: Int
    var maxlevel_given: Int
    var axis: Int
    var fitted: Bool
    # Pelt's fit and last predict
    var samples: List[Float64]
    var n: Int
    var d: Int
    var breakpoints: List[Int64]
    # WaveletPacket's tree: the data (rows x cols), the line geometry, the levels' lengths and word offsets, the
    # coefficients (module note), and the queries' blocks
    var data: List[Float32]
    var data_rows: Int
    var data_cols: Int
    var axis_at: Int
    var outer: Int
    var inner: Int
    var flen: Int
    var maxlevel: Int
    var lengths: List[Int]
    var offsets: List[Int]
    var coeffs: List[Float32]
    var level: Int
    var level_freq: Bool
    var level_rows: List[Float32]
    var level_index: List[Int64]
    var node_level: Int
    var node_index: Int
    var recon: List[Float32]
    var recon_rows: Int
    var recon_cols: Int
    # lane leftovers-a (care-trees-stats left item): the reconstruction IS `data` (reconstruct(update=True), or
    # maxlevel 0): its block answers `data`'s words, `recon` stays empty (was a whole copy of the result into `data`, or
    # of `data` into `recon`). Only a fit writes `data`, and a fit clears this with the reconstruction.
    var recon_is_data: Bool
    var scalars: List[Float64]
    # lane wiring-rows (parity-main G12 W8): the last get_level's node paths as TEXT values (WP_BLOCK_LEVEL_PATHS) and
    # the last __getitem__'s path (WP_BLOCK_NODE_PATH), made at their export
    var level_paths: List[UInt8]
    var node_path: List[UInt8]
    # THE STATE'S DATA IN SLOTS OF ITS OWN (lane w1178): of a fit whose X lay in a hand-off slot, a copy of it (Pelt's
    # samples, a tree's data), a tree's coefficients, and what the last get_level, __getitem__ and reconstruct answered, one
    # slot each (an empty list: none). The programs then read and write them where they lie, and the host lists above are
    # empty until a caller reads the block they hold (`_shown`)
    var data_there: List[ArcPointer[MemberLeft]]
    var coeffs_there: List[ArcPointer[MemberLeft]]
    var level_there: List[ArcPointer[MemberLeft]]
    var node_there: List[ArcPointer[MemberLeft]]
    var recon_there: List[ArcPointer[MemberLeft]]
    var node_rows: List[Float32]

    def __init__(out self):
        self.data_there = List[ArcPointer[MemberLeft]]()
        self.coeffs_there = List[ArcPointer[MemberLeft]]()
        self.level_there = List[ArcPointer[MemberLeft]]()
        self.node_there = List[ArcPointer[MemberLeft]]()
        self.recon_there = List[ArcPointer[MemberLeft]]()
        self.node_rows = List[Float32]()
        self.kind = SIGNAL_KIND_PELT
        self.min_size = 2
        self.jump = 5
        self.order = 1
        self.mode = 0
        self.maxlevel_given = -1
        self.axis = -1
        self.fitted = False
        self.samples = List[Float64]()
        self.n = 0
        self.d = 0
        self.breakpoints = List[Int64]()
        self.data = List[Float32]()
        self.data_rows = 0
        self.data_cols = 0
        self.axis_at = 1
        self.outer = 1
        self.inner = 1
        self.flen = 0
        self.maxlevel = 0
        self.lengths = List[Int]()
        self.offsets = List[Int]()
        self.coeffs = List[Float32]()
        self.level = -1
        self.level_freq = False
        self.level_rows = List[Float32]()
        self.level_index = List[Int64]()
        self.node_level = -1
        self.node_index = 0
        self.recon = List[Float32]()
        self.recon_rows = 0
        self.recon_cols = 0
        self.recon_is_data = False
        self.scalars = List[Float64]()
        self.level_paths = List[UInt8]()
        self.node_path = List[UInt8]()

    def there(self) -> Bool:
        """The state's data lies in slots of its own."""
        return len(self.data_there) > 0

    def clear(mut self):
        self.data_there = List[ArcPointer[MemberLeft]]()
        self.coeffs_there = List[ArcPointer[MemberLeft]]()
        self.level_there = List[ArcPointer[MemberLeft]]()
        self.node_there = List[ArcPointer[MemberLeft]]()
        self.recon_there = List[ArcPointer[MemberLeft]]()
        self.node_rows = List[Float32]()
        self.fitted = False
        self.samples = List[Float64]()
        self.n = 0
        self.d = 0
        self.breakpoints = List[Int64]()
        self.data = List[Float32]()
        self.data_rows = 0
        self.data_cols = 0
        self.lengths = List[Int]()
        self.offsets = List[Int]()
        self.coeffs = List[Float32]()
        self.level = -1
        self.level_rows = List[Float32]()
        self.level_index = List[Int64]()
        self.node_level = -1
        self.recon = List[Float32]()
        self.recon_rows = 0
        self.recon_cols = 0
        self.recon_is_data = False
        self.scalars = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# SignalMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's lists are freed after the unlock). V4: the store became MemberStoreTable[SignalMemberSlot]
# (generation / live moved from the slot to the store's cell); name and version moved together. V3: recon_is_data
# (leftovers-a). V5: the state's data in slots (`data_there` and the others).
comptime _STORE = MemberStore[SignalMemberSlot, "MojolearnSignalMemberStoreV5", 5, "signal", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[SignalMemberSlot, MutUntrackedOrigin]


# ---------------------------------------------------------------- the state's data in slots of its own


def _kept(var slot: MemberHandoff) -> List[ArcPointer[MemberLeft]]:
    """`slot` as one of the state's own, freed with the last holder."""
    var out = List[ArcPointer[MemberLeft]](capacity=1)
    out.append(ArcPointer(MemberLeft(slot^)))
    return out^


def _raw(kept: List[ArcPointer[MemberLeft]]) raises -> Int:
    """The device address of a slot's words, for the programs that read and write arrays where they lie (signal/sig_plan.mojo
    SIG_ON_*): the signal family's context is the session's, which the slots live on. Good while the slot is held."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: the CPU library holds no device slot")
    else:
        ref h = kept[0][].slot
        var words = fold_x_view(member_x_word(h.view()), h.rows * h.cols)
        var at = Int(words.unsafe_ptr())
        _ = words^  # (one more reference to the store's buffer, which the slot keeps)
        return at


def _part_there(call: _Call, src: List[ArcPointer[MemberLeft]], first: Int, rows: Int, cols: Int) raises -> MemberHandoff:
    """A fresh slot of the rows x cols words of `src` from word `first` on, copied on the device."""
    var h = member_handoff_new(call[].route, rows, cols)
    member_handoff_placed(call[].route, src[0][].slot, member_x_word(h.view()), rows * cols, [first], [1])
    return h^


def _shown(call: _Call, kept: List[ArcPointer[MemberLeft]], rows: Int, cols: Int, mut home: List[Float32]) raises:
    """A block that lies in a slot, as the export asks it: its view for a caller that keeps answers on the device
    (core/member_host_door.mojo `_result_exports`), else host words, read out once into `home`, which holds them until the
    block changes."""
    if call[].dst.home == MEMBER_HOME_HANDOFF:
        call[].dst = MemberMatrix(kept[0][].slot.slot, rows, cols, MEMBER_F32)
        call[].dst.home = MEMBER_HOME_HANDOFF
        return
    if len(home) != rows * cols:
        home = member_handoff_part(kept[0][].slot, 0, rows * cols)
    call[].dst = MemberMatrix(Int(home.unsafe_ptr()), rows, cols, MEMBER_F32)


def _mint(words: _Words, count: Int) raises -> Int:
    var kind = Int(words[unsafe_offset=0])
    if kind == SIGNAL_KIND_PELT and count != _PELT_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Pelt member takes four parameter words (kind 0, model code, min_size, jump)")
    if kind == SIGNAL_KIND_WAVELET_PACKET and count != _WP_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a WaveletPacket member takes five parameter words (kind 1, wavelet order, mode code,"
            + " maxlevel (-1 None), axis)")
    if kind != SIGNAL_KIND_PELT and kind != SIGNAL_KIND_WAVELET_PACKET:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: signal member kind " + String(kind) + " is not published (0 Pelt, 1 WaveletPacket)")
    # the state is built here, outside the store's lock (a default state is clear), then minted
    var state = SignalMemberSlot()
    state.kind = kind
    if kind == SIGNAL_KIND_PELT:
        state.min_size = Int(words[unsafe_offset=2])
        state.jump = Int(words[unsafe_offset=3])
    else:
        state.order = Int(words[unsafe_offset=1])
        state.mode = Int(words[unsafe_offset=2])
        state.maxlevel_given = Int(words[unsafe_offset=3])
        state.axis = Int(words[unsafe_offset=4])
    return _STORE.mint(state^)


# ---------------------------------------------------------------- RUN: the route's entry over program words


def _run(call: _Call, words: List[Int64]) raises:
    """ONE RUN of the programs in `words` (SIG_WORDS each, back to back) on the route's entry (the host or device
    image's signal table, operation SIGNAL_OP_RUN_WORDS: the door's one job)."""
    var a: Array[Int, 1] = [Int(words.unsafe_ptr())]
    var p: Array[Int, 1] = [len(words)]
    var f: Array[Float64, 0] = []
    _ = native_descriptor_call_fixed(call[].route.entry.call, SIGNAL_OP_RUN_WORDS, a, p, f)


def _program(mut words: List[Int64], op: Int, x: Int, y: Int, b: Int, a: Int, outer: Int, inner: Int, n: Int,
             n_out: Int, nc: Int) -> Int:
    """Append one program's words (bindings/signal_door.mojo `_program`'s layout); its first word's index."""
    var at = len(words)
    words.resize(at + SIG_WORDS, Int64(0))
    words[at] = Int64(op)
    words[at + 1] = Int64(x)
    words[at + 2] = Int64(y)
    words[at + 3] = Int64(b)
    words[at + 4] = Int64(a)
    words[at + 7] = Int64(outer)
    words[at + 8] = Int64(inner)
    words[at + 9] = Int64(n)
    words[at + 10] = Int64(n_out)
    words[at + 11] = Int64(nc)
    return at


def _f32_table(values: List[Float64]) -> List[Float32]:
    """A filter's float64 taps rounded once to float32 (the door's `_f32`: what every kernel reads)."""
    var out = List[Float32](capacity=len(values) if len(values) > 0 else 1)
    for i in range(len(values)):  # driver-loop: over the filter's taps (2 .. 16)
        out.append(Float32(values[i]))
    if len(out) == 0:
        out.append(Float32(0))
    return out^


from core.member_call_words import member_option_count as _options


def _whole_x(call: _Call, est: String) raises:
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + est + " member reads X whole: no row or column index")
    if call[].x.home == MEMBER_HOME_DEVICE:
        raise Error("TypeError: a " + est + " member reads X as a dense host view")


# ---------------------------------------------------------------- Pelt


def _pelt_fit(slot: _Slot, call: _Call) raises:
    """`Pelt.fit(signal)` (and the fit half of `fit_predict(signal, pen)`): the signal kept as float64 n x d, read AS
    THE CALLER GAVE IT (the kind's capability `_X_AS_GIVEN`: the core hands X over uncast, module note), as the door's
    `_samples64` admits it (`admit_typed(signal, "<f8")`): float64 words copied, float32 / int32 / int64 words widened
    exactly as numpy's float64 conversion widens them, a column-major X (R's matrices) transposed in the same one pass,
    a row stride honoured. ONE pass over the samples, split into row tasks across the host's cores
    (core/member_convert.mojo). With fit_output MEMBER_OP_PREDICT (fit_predict), predict(pen) follows on the kept
    signal, its breakpoints kept as the method's RESULT block."""
    _whole_x(call, _PELT)
    var predict_after = call[].fit_output == MEMBER_OP_PREDICT
    if call[].fit_output != 0 and not predict_after:
        raise Error("NotImplementedError: mojolearn core C API: a Pelt fit writes no output but fit_predict's "
            + "breakpoints (fit_output MEMBER_OP_PREDICT), got fit_output " + String(call[].fit_output))
    var n = call[].x.rows if call[].x.rows > 0 else 0
    var d = call[].x.cols if call[].x.cols > 0 else 0
    var dtype = call[].x.dtype & (_COLUMN_MAJOR - 1)
    var column_major = (call[].x.dtype & _COLUMN_MAJOR) != 0 and n > 1 and d > 1
    var item = 0
    if dtype == MEMBER_F64 or dtype == MEMBER_I64:
        item = 8
    elif dtype == MEMBER_F32 or dtype == MEMBER_I32:
        item = 4
    if item == 0 or (n * d > 0 and call[].x.data == 0):
        raise Error("TypeError: Pelt reads the signal as a float64, float32, int32 or int64 array of shape (n_samples, "
            + "n_features)")
    slot[].clear()
    if call[].x.data < 0:
        # a signal in a hand-off slot: a slot of the state's own holds its words, float32 or float64 as they were given
        # (signal/device/sig_device.mojo `_up64` widens the first exactly, as the pass below does)
        var parts = MemberBlockParts()
        var wide = dtype == MEMBER_F64
        parts.words_at(call[].x.data, n * d * (2 if wide else 1))
        var h = member_handoff_block(call[].route, parts)
        h.rows = n
        h.cols = d
        h.dtype = MEMBER_F64 if wide else MEMBER_F32
        slot[].data_there = _kept(h^)
    else:
        slot[].samples = List[Float64](unsafe_uninit_length=max(n * d, 1))
    if n * d > 0 and not slot[].there():
        var first = call[].x.data + call[].x.offset * call[].x.stride * item
        if column_major:
            # element (i, j) at first + (i + j * n) words: read as d rows of n, written transposed (row-major n x d)
            member_convert(first, dtype, n, Int(slot[].samples.unsafe_ptr()), MEMBER_F64, d, n, True)
        else:
            var stride = call[].x.stride if call[].x.stride >= d else d
            member_convert(first, dtype, stride, Int(slot[].samples.unsafe_ptr()), MEMBER_F64, n, d, False)
    slot[].n = n
    slot[].d = d
    slot[].fitted = True
    if predict_after:
        # fit_predict(signal, pen) = fit(signal).predict(pen) (bindings/mojolearn/_signal_api.py:1043-1045): the fit
        # above is kept whatever predict says, as Python's object stays fitted when its predict raises
        if _options(call) < 1:
            raise Error("TypeError: Pelt.fit_predict() missing 1 required positional argument: 'pen'")
        _pelt_predict(slot, call)


def _pelt_predict(slot: _Slot, call: _Call) raises:
    """`Pelt.predict(pen)` (bindings/signal_door.mojo `_pelt_predict`): the door's refusals in its order after the
    keyword's own checks, one SIG_OP_PELT program, the breakpoints kept as the RESULT block."""
    if not slot[].fitted:
        raise Error("ValueError: Pelt.predict: call fit(signal) first")
    if _options(call) < 1:
        raise Error("TypeError: Pelt.predict() missing 1 required positional argument: 'pen'")
    var pen = _Words(unsafe_from_address=call[].params)[unsafe_offset=0]
    var n = slot[].n
    if n < slot[].min_size:
        raise Error("ValueError: mojolearn.signal.Pelt: the signal has fewer samples than min_size")
    # [count, breakpoints...]: n + 1 int64 words, written by the program
    var out = List[Int64](length=n + 1, fill=Int64(0))
    var words = List[Int64]()
    var samples = member_x_word(slot[].data_there[0][].slot.view()) if slot[].there() else Int(slot[].samples.unsafe_ptr())
    var at = _program(words, SIG_OP_PELT, samples, Int(out.unsafe_ptr()), 0, 0, 1, 1, n, n, slot[].d)
    words[at + 12] = Int64(slot[].min_size)
    words[at + 13] = Int64(slot[].jump)
    words[at + 19] = Int64(Int(bitcast[DType.uint64](pen)))
    _run(call, words)
    slot[].breakpoints = out^


def _pelt_export(slot: _Slot, call: _Call, block: Int) raises:
    if block == SIGNAL_BLOCK_SAMPLES:
        if not slot[].fitted:
            raise Error("NotFittedError: this Pelt has no signal yet: call fit(signal) first")
        if slot[].there() and len(slot[].samples) == 0:
            # the samples of a signal that lies in a slot, read out once, as float64
            var n = slot[].n
            var d = slot[].d
            ref h = slot[].data_there[0][].slot
            var home = member_handoff_part(h, 0, n * d * (2 if h.dtype == MEMBER_F64 else 1))
            slot[].samples = List[Float64](unsafe_uninit_length=n * d)
            member_convert(Int(home.unsafe_ptr()), h.dtype, d, Int(slot[].samples.unsafe_ptr()), MEMBER_F64, n, d, False)
            _ = len(home)  # read through its address above
        call[].dst = MemberMatrix(Int(slot[].samples.unsafe_ptr()), slot[].n, slot[].d, MEMBER_F64)
    elif block == SIGNAL_BLOCK_BREAKPOINTS:
        if len(slot[].breakpoints) < 1:
            raise Error("ValueError: Pelt.predict: call predict(pen) first")
        var count = Int(slot[].breakpoints[0])
        call[].dst = MemberMatrix(Int(slot[].breakpoints.unsafe_ptr()) + 8, 1, count, MEMBER_I64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Pelt member has no fitted block " + String(block))


def _pelt_import(slot: _Slot, call: _Call) raises:
    """The samples block (float64 n x d, FAMILY) and MEMBER_IMPORT_DONE: the state is fitted (what fit keeps)."""
    if call[].block == SIGNAL_BLOCK_SAMPLES:
        slot[].fitted = False
        if not call[].x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Pelt samples block is dense host float64")
        slot[].clear()  # (a signal kept in a slot goes)
        var count = call[].x.rows * call[].x.cols
        slot[].samples = List[Float64](unsafe_uninit_length=count)
        unsafe_memcpy(dest=slot[].samples.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=count)
        slot[].n = call[].x.rows
        slot[].d = call[].x.cols
        slot[].breakpoints = List[Int64]()
    elif call[].block == SIGNAL_BLOCK_BREAKPOINTS:
        # the breakpoints of the last predict (1 x count int64; empty before a predict), kept as [count, values...].
        # The RESTORE walk imports this block LAST, so it arrives WITH MEMBER_IMPORT_DONE (capi/mojolearn_core.h "the
        # last with MOJOLEARN_IMPORT_DONE"; care-signal: the branch required DONE clear and dropped the block)
        if not call[].x.dense_host(MEMBER_I64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the Pelt breakpoints block is dense host int64")
        var points = call[].x.rows * call[].x.cols
        var kept = List[Int64]()
        if points > 0:
            kept = List[Int64](length=points + 1, fill=Int64(points))
            unsafe_memcpy(dest=kept.unsafe_ptr().unsafe_offset(1), src=_I64P(unsafe_from_address=call[].x.data), count=points)
        slot[].breakpoints = kept^
    elif (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Pelt member has no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) != 0:
        if slot[].n <= 0 or len(slot[].samples) != slot[].n * slot[].d:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted Pelt state needs its samples block")
        slot[].fitted = True


# ---------------------------------------------------------------- WaveletPacket


@always_inline
def _node_words(slot: _Slot, level: Int) -> Int:
    return slot[].outer * slot[].lengths[level] * slot[].inner


@always_inline
def _node_place(slot: _Slot, level: Int, index: Int) -> Int:
    """The place of node `index` (natural order) of `level` >= 1 in the coefficient block: its first word's number."""
    return slot[].offsets[level] + index * _node_words(slot, level)


@always_inline
def _node_address(slot: _Slot, level: Int, index: Int) -> Int:
    """`_node_place` in the host's block."""
    return Int(slot[].coeffs.unsafe_ptr()) + 4 * _node_place(slot, level, index)


def _shape_with(slot: _Slot, length: Int) -> Tuple[Int, Int]:
    """The data's (rows, cols) with `length` on the transformed axis."""
    if slot[].axis_at == 1:
        return (slot[].outer, length)
    return (length, slot[].inner)


def _wp_geometry(slot: _Slot, rows: Int, cols: Int, flen: Int, saved_maxlevel: Int) raises -> Int:
    """The tree's line geometry, its levels' lengths and word offsets and SCALARS [maxlevel] for data of rows x cols and
    filters of `flen` taps: the fit's (maxlevel from the settings, `saved_maxlevel` -1) and a loaded state's (its saved
    maxlevel; lane w19-core: one body, moved out of `_wp_fit`). Returns the coefficient words. Metadata only, one pass
    over the levels."""
    # the axis (core/schema/signal.json refused anything outside -2 .. 1, the door's `_axis` words for rank 2)
    var axis_at = slot[].axis + 2 if slot[].axis < 0 else slot[].axis
    slot[].axis_at = axis_at
    slot[].outer = rows if axis_at == 1 else 1
    slot[].inner = 1 if axis_at == 1 else cols
    var n = cols if axis_at == 1 else rows
    slot[].flen = flen
    var maxlevel = saved_maxlevel if saved_maxlevel >= 0 else (
        slot[].maxlevel_given if slot[].maxlevel_given >= 0 else dwt_max_level(n, flen))
    # the levels' lengths and word offsets (metadata, one pass over the levels)
    slot[].lengths = List[Int]()
    slot[].offsets = List[Int]()
    slot[].lengths.append(n)
    slot[].offsets.append(0)
    var total = 0
    for level in range(1, maxlevel + 1):  # driver-loop: over the tree's levels
        var length = dwt_length(slot[].lengths[level - 1], flen, slot[].mode)
        var words_here = slot[].outer * length * slot[].inner
        if level > 30 or total + (1 << level) * words_here > _WP_MAX_WORDS:
            slot[].clear()
            raise Error("ValueError: mojolearn.signal.WaveletPacket: maxlevel=" + String(maxlevel) + " makes a tree "
                + "of more than 2**30 coefficients (2**maxlevel nodes); pass a smaller maxlevel")
        slot[].offsets.append(total)
        total += (1 << level) * words_here
        slot[].lengths.append(length)
    slot[].maxlevel = maxlevel
    # the tree's layout words (module note: maxlevel, the axis the lines run along, the wavelet whose taps sized the
    # levels), so an import can tell a tree laid out for other settings (lane w22-core)
    var scalars: List[Float64] = [Float64(maxlevel), Float64(axis_at), Float64(slot[].order)]
    slot[].scalars = scalars^
    return total


def _wp_import(slot: _Slot, call: _Call) raises:
    """THE STATE WALK of a WaveletPacket read back (lane w19-core; core/member_walk.mojo): the data (FAMILY, float32
    rows x cols: a new state, the earlier tree goes), SCALARS [maxlevel] and the coefficients (FAMILY + 8, 1 x total:
    the tree as `tree[path] = data` may have edited it, so it is read, never recomputed). MEMBER_IMPORT_DONE lays the
    geometry out from the data's shape and the saved maxlevel (`_wp_geometry`, the fit's body), checks the coefficients
    hold the tree's words and marks the state fitted. No program runs. One copy per block."""
    var block = call[].block
    if block == SIGNAL_BLOCK_SAMPLES:
        slot[].clear()
        if call[].x.rows < 1 or call[].x.cols < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the WaveletPacket state's data block is rows x cols")
        slot[].data = walk_take_f32(call[].x, _WP, "data", call[].x.rows * call[].x.cols)
        slot[].data_rows = call[].x.rows
        slot[].data_cols = call[].x.cols
    elif slot[].data_rows < 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the WaveletPacket state imports its data block first")
    elif block == MEMBER_BLOCK_SCALARS:
        slot[].scalars = walk_take_f64(call[].x, _WP, "scalars")  # [maxlevel] (older walks) or the 3 layout words
    elif block == WP_BLOCK_COEFFS:
        slot[].coeffs = walk_take_f32(call[].x, _WP, "coefficients")
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a WaveletPacket member imports no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var words = len(slot[].scalars)
    var maxlevel = Int(slot[].scalars[0]) if words == 1 or words == 3 else -1
    if maxlevel < 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a loaded WaveletPacket state needs its scalars block [maxlevel] or [maxlevel, axis, "
            + "wavelet order]")
    var saved_axis = Int(slot[].scalars[1]) if words == 3 else -1
    var saved_order = Int(slot[].scalars[2]) if words == 3 else slot[].order
    var flen = wavelet_taps(slot[].order)
    var total = _wp_geometry(slot, slot[].data_rows, slot[].data_cols, flen, maxlevel)
    # lane w22-core (was signal_member.mojo:538): a tree laid out for another axis, wavelet or maxlevel than this
    # state's settings is refused, never read under this state's layout (set_params of a fitted state carried the
    # coefficients whenever the word counts matched: axis 0 <-> 1 of a square X, two wavelets of equal taps). scikit-learn's
    # rule: a changed parameter that changes what the fit means needs a new fit; the carry's refusal makes the new
    # parameters wait for it (core/member_host_params.mojo). The maxlevel this state's settings ask for: its given one,
    # else the largest useful for the data (`_wp_geometry`'s rule). Metadata, once per import
    var n = slot[].data_cols if slot[].axis_at == 1 else slot[].data_rows
    var asked = slot[].maxlevel_given if slot[].maxlevel_given >= 0 else dwt_max_level(n, flen)
    if (saved_axis >= 0 and saved_axis != slot[].axis_at) or saved_order != slot[].order or asked != maxlevel:
        slot[].clear()
        raise Error("ValueError: WaveletPacket: the fitted tree was laid out for another axis, wavelet or maxlevel than "
            + "these parameters; a changed axis, wavelet or maxlevel needs a new fit")
    if len(slot[].coeffs) != total:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a loaded WaveletPacket state's coefficients block holds " + String(len(slot[].coeffs))
            + " words; its tree has " + String(total))
    slot[].fitted = True


def _wp_fit(slot: _Slot, call: _Call) raises:
    """`WaveletPacket(data, ...)`'s decomposition (bindings/signal_door.mojo `_wp_decompose`) over X (module note)."""
    _whole_x(call, _WP)
    if call[].fit_output != 0:
        raise Error("NotImplementedError: mojolearn core C API: a WaveletPacket fit writes no output")
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a WaveletPacket member reads the data as a dense host float32 rows x cols view")
    slot[].clear()
    var rows = call[].x.rows
    var cols = call[].x.cols
    var filters = WaveletFilters(slot[].order)
    var flen = len(filters.dec_lo)
    var total = _wp_geometry(slot, rows, cols, flen, -1)
    var maxlevel = slot[].maxlevel
    # the data, kept (Python's root node and `data`); every word of the coefficients is written by one DWT program. Of an X
    # in a hand-off slot both lie in slots of the state's own, which the programs read and write where they lie
    slot[].data_rows = rows
    slot[].data_cols = cols
    var data_at: Int
    var coeffs_at = 0
    var on = 0
    if call[].x.data < 0:
        slot[].data_there = _kept(member_handoff_copy(call[].route, member_word_view(call[].x.data, rows, cols)))
        data_at = _raw(slot[].data_there)
        on = SIG_ON_X | SIG_ON_ANSWER
        if total > 0:
            slot[].coeffs_there = _kept(member_handoff_new(call[].route, 1, total))
            coeffs_at = _raw(slot[].coeffs_there)
    else:
        slot[].data = List[Float32](unsafe_uninit_length=rows * cols)
        unsafe_memcpy(dest=slot[].data.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=rows * cols)
        slot[].coeffs = List[Float32](unsafe_uninit_length=total)
        data_at = Int(slot[].data.unsafe_ptr())
        coeffs_at = Int(slot[].coeffs.unsafe_ptr())
    if maxlevel > 0:
        var dec_lo = _f32_table(filters.dec_lo)
        var dec_hi = _f32_table(filters.dec_hi)
        var words = List[Int64]()
        for level in range(1, maxlevel + 1):  # driver-loop: over the levels
            for i in range(1 << (level - 1)):  # driver-loop: over the parent level's nodes, natural order
                var parent = data_at if level == 1 else coeffs_at + 4 * _node_place(slot, level - 1, i)
                var at = _program(words, SIG_OP_DWT | on, parent, coeffs_at + 4 * _node_place(slot, level, 2 * i),
                                  Int(dec_lo.unsafe_ptr()), Int(dec_hi.unsafe_ptr()), slot[].outer, slot[].inner,
                                  slot[].lengths[level - 1], slot[].lengths[level], flen)
                words[at + 6] = Int64(coeffs_at + 4 * _node_place(slot, level, 2 * i + 1))
                words[at + 12] = Int64(slot[].mode)
        _run(call, words)
        _ = len(dec_lo)  # the tables are read by the programs above: keep them alive past the RUN
        _ = len(dec_hi)
    slot[].fitted = True


def _wp_unfitted() raises:
    raise Error("NotFittedError: this WaveletPacket has no data yet: call fit(data) "
        + "first")


def _wp_get_level(slot: _Slot, call: _Call) raises:
    """`WaveletPacket.get_level(level, order)` (bindings/signal_door.mojo `_wp_level`): the level's range in the
    door's words, then its nodes in natural or pywt's frequency order as the RESULT blocks (module note)."""
    if not slot[].fitted:
        _wp_unfitted()
    if _options(call) < 1:
        raise Error("TypeError: WaveletPacket.get_level() missing 1 required positional argument: 'level'")
    var words = _Words(unsafe_from_address=call[].params)
    var level = Int(words[unsafe_offset=0])
    var freq = _options(call) > 1 and words[unsafe_offset=1] != 0.0
    var maxlevel = slot[].maxlevel
    if level < 1 or level > maxlevel:
        raise Error("ValueError: The level must be between 1 and maxlevel=" + String(maxlevel) + ", got "
                    + String(level))
    var count = 1 << level
    # the natural indexes in the order asked: natural, or pywt's Gray code (`_wp_paths(level, True)`: each step
    # puts 'a' before every path and 'd' before every path in reverse order; the new character is the most
    # significant bit of the natural index)
    var index = List[Int64](capacity=count)
    index.append(Int64(0))
    index.append(Int64(1))
    if freq:
        for depth in range(1, level):  # driver-loop: over the levels (path codes, metadata)
            var grown = List[Int64](capacity=2 * len(index))
            for i in range(len(index)):  # driver-loop: over the level's paths
                grown.append(index[i])
            for i in range(len(index) - 1, -1, -1):  # driver-loop: over the level's paths, reversed
                grown.append(Int64(1 << depth) | index[i])
            index = grown^
    else:
        index = List[Int64](capacity=count)
        for i in range(count):  # driver-loop: over the level's nodes (their codes)
            index.append(Int64(i))
    slot[].level = level
    slot[].level_freq = freq
    slot[].level_index = index^
    if slot[].there():
        # the level's rows in a slot of their own, in the order asked
        var rows = _part_there(call, slot[].coeffs_there, _node_place(slot, level, 0), count, _node_words(slot, level))
        slot[].level_there = _kept(rows^)
        if freq:
            slot[].level_there = _kept(member_handoff_rows(slot[].level_there[0][].slot, slot[].level_index))
        slot[].level_rows = List[Float32]()
    elif freq:
        # one copy of the level's rows in that order (natural order is a view of the coefficients: no copy)
        var node = _node_words(slot, level)
        slot[].level_rows = List[Float32](unsafe_uninit_length=count * node)
        for i in range(count):  # driver-loop: over the level's nodes (one memcpy each)
            unsafe_memcpy(dest=slot[].level_rows.unsafe_ptr().unsafe_offset(i * node),
                          src=_F32P(unsafe_from_address=_node_address(slot, level, Int(slot[].level_index[i]))),
                          count=node)
    else:
        slot[].level_rows = List[Float32]()


def _path_text(level: Int, index: Int) -> String:
    """Python's repr of the node path of (`level`, natural `index`)."""
    var path = String("'")
    for k in range(level - 1, -1, -1):  # small-loop(the path's characters: its level)
        path += "d" if ((index >> k) & 1) != 0 else "a"
    return path + "'"


def _wp_node(slot: _Slot, call: _Call) raises:
    """`WaveletPacket[path]` (bindings/signal_door.mojo `_wp_missing` for a path that is no node): the node kept
    for its RESULT block (the root '' is the data)."""
    if not slot[].fitted:
        _wp_unfitted()
    if _options(call) < 2:
        raise Error("TypeError: WaveletPacket.__getitem__() missing 1 required positional argument: 'path'")
    var words = _Words(unsafe_from_address=call[].params)
    var count = _options(call)
    var level = Int(words[unsafe_offset=WP_PATH_LEVEL])
    var index = Int(words[unsafe_offset=WP_PATH_INDEX])
    var shown = String("")
    if level < 0:
        # the bytes of the value's repr, one per word (signal/signal_schema.mojo `wp_path_hook`)
        var length = Int(words[unsafe_offset=WP_PATH_TEXT_BYTES]) if count > WP_PATH_TEXT_BYTES else 0
        var bytes = List[UInt8](capacity=length)
        for i in range(length):  # small-loop(the bytes of one refused path's repr)
            if WP_PATH_TEXT_AT + i < count:
                bytes.append(UInt8(Int(words[unsafe_offset=WP_PATH_TEXT_AT + i])))
        shown = String(from_utf8=Span(bytes))
    elif level > slot[].maxlevel:
        shown = _path_text(level, index)
    if level < 0 or level > slot[].maxlevel:
        raise Error("IndexError: Path " + shown + " is not a node of this tree (maxlevel " + String(slot[].maxlevel)
                    + ")")
    slot[].node_level = level
    slot[].node_index = index
    _node_left(slot, call)


def _node_left(slot: _Slot, call: _Call) raises:
    """The node last asked for, or written, in a slot of its own, for a tree that lies in slots (the root is the data)."""
    var level = slot[].node_level
    if not slot[].there() or level == 0:
        return
    slot[].node_rows = List[Float32]()
    var shape = _shape_with(slot, slot[].lengths[level])
    slot[].node_there = _kept(_part_there(call, slot[].coeffs_there, _node_place(slot, level, slot[].node_index), shape[0],
                                          shape[1]))


def _wp_set_node(slot: _Slot, call: _Call) raises:
    """`tree[path] = data` (lane doors-data D3; the deleted door's reconstruct read each node holder's CURRENT data, so
    an edited node, pywt's denoise idiom, was reconstructed from): the node's coefficients replaced in place in the
    tree's coefficient block (the root '' replaces the data). The data must hold the node's element count in its shape
    (a vector for a node of one row or one column); refused in words otherwise. The node is then what __getitem__'s
    block answers. One copy of the node's words, once per call."""
    if not slot[].fitted:
        _wp_unfitted()
    var count = _options(call)
    if count < _WP_SET_DATA_AT:
        raise Error("TypeError: WaveletPacket.__setitem__() missing required positional arguments: 'path' and 'data'")
    var words = _Words(unsafe_from_address=call[].params)
    var level = Int(words[unsafe_offset=_WP_SET_PATH_AT + WP_PATH_LEVEL])
    var index = Int(words[unsafe_offset=_WP_SET_PATH_AT + WP_PATH_INDEX])
    if level < 0 or level > slot[].maxlevel:
        var shown = String("")
        if level < 0:
            var length = Int(words[unsafe_offset=_WP_SET_PATH_AT + WP_PATH_TEXT_BYTES])
            var bytes = List[UInt8](capacity=length)
            for i in range(length):  # small-loop(the bytes of one refused path's repr)
                bytes.append(UInt8(Int(words[unsafe_offset=_WP_SET_PATH_AT + WP_PATH_TEXT_AT + i])))
            shown = String(from_utf8=Span(bytes))
        else:
            shown = _path_text(level, index)
        raise Error("IndexError: Path " + shown + " is not a node of this tree (maxlevel " + String(slot[].maxlevel)
                    + ")")
    var rows = Int(words[unsafe_offset=1])
    var cols = Int(words[unsafe_offset=2])
    var want_rows = slot[].data_rows
    var want_cols = slot[].data_cols
    if level > 0:
        var shape = _shape_with(slot, slot[].lengths[level])
        want_rows = shape[0]
        want_cols = shape[1]
    var vector_ok = rows == 1  # a flat vector of the node's element count, row-major (a C caller's one-row form)
    if rows * cols != want_rows * want_cols or (not vector_ok and (rows != want_rows or cols != want_cols)):
        raise Error("ValueError: WaveletPacket.__setitem__: the data for node " + _path_text(level, index)
                    + " has shape (" + String(rows) + ", " + String(cols) + "); the node holds (" + String(want_rows)
                    + ", " + String(want_cols) + ")")
    var n = want_rows * want_cols
    # the elements are the LAST words (appended after every option word the call's params wrote)
    var data_at = count - (n + 1) // 2
    if data_at < _WP_SET_DATA_AT:
        raise Error("ValueError: WaveletPacket.__setitem__: the data's elements are missing from the call's words")
    var values = member_words_take_f32(call[].params, data_at, n)
    var dst = 0
    if not slot[].there():
        dst = Int(slot[].data.unsafe_ptr()) if level == 0 else _node_address(slot, level, index)
    elif n > 0:
        # the caller's numbers up once, and laid over the node's words where they lie; the host copies of the block go
        var given = MemberLeft(member_handoff_input(call[].route, Int(values.unsafe_ptr()), 1, n))
        var whole = MemberMatrix()
        var place = 0
        if level == 0:
            whole = slot[].data_there[0][].slot.view()
            slot[].data = List[Float32]()
        else:
            whole = slot[].coeffs_there[0][].slot.view()
            place = _node_place(slot, level, index)
            slot[].coeffs = List[Float32]()
        whole.cols = whole.rows * whole.cols  # (the block as one row, whose columns from `place` on are the node's)
        whole.rows = 1
        whole.stride = whole.cols
        member_handoff_columns(call[].route, given.slot.view(), member_identity_columns(n), whole, place, 1.0)
        _ = given.slot.given()  # read by the launch above
    if n > 0 and dst != 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dst), src=values.unsafe_ptr(), count=n)
    _ = len(values)
    if level == 0 and slot[].recon_is_data:
        # the data was the last reconstruction's answer: the reconstruction block no longer answers it
        slot[].recon_is_data = False
        slot[].recon_rows = 0
    slot[].node_level = level
    slot[].node_index = index
    slot[].level = -1  # a kept get_level answer (a freq copy) is stale: get_level is called again
    _node_left(slot, call)


def _wp_reconstruct(slot: _Slot, call: _Call) raises:
    """`WaveletPacket.reconstruct(update=True)` (bindings/signal_door.mojo `_wp_reconstruct`): the leaves at maxlevel
    in natural order, one IDWT per sibling pair bottom up, each parent cropped to min(its level's length, 2 n - flen
    + 2), all in one RUN (module note); maxlevel 0 answers the data. With update the data becomes the result."""
    if not slot[].fitted:
        _wp_unfitted()
    var update = True
    if _options(call) >= 1:
        update = _Words(unsafe_from_address=call[].params)[unsafe_offset=0] != 0.0
    var maxlevel = slot[].maxlevel
    if maxlevel == 0:
        slot[].recon = List[Float32]()
        slot[].recon_is_data = True  # the data answered as it is (no copy)
        slot[].recon_rows = slot[].data_rows
        slot[].recon_cols = slot[].data_cols
        return
    var filters = WaveletFilters(slot[].order)
    var flen = slot[].flen
    var rec_lo = _f32_table(filters.rec_lo)
    var rec_hi = _f32_table(filters.rec_hi)
    # each level's output length (the parent's crop) and the scratch words of the levels above the root
    var keep = List[Int](length=maxlevel + 1, fill=0)
    var cur = slot[].lengths[maxlevel]
    var at = List[Int](length=maxlevel + 1, fill=0)
    var scratch_words = 0
    for lv in range(maxlevel, 0, -1):  # driver-loop: over the levels, bottom up (lengths, metadata)
        keep[lv] = min(slot[].lengths[lv - 1], idwt_length(cur, flen, slot[].mode))
        cur = keep[lv]
        if lv > 1:
            at[lv] = scratch_words
            scratch_words += (1 << (lv - 1)) * slot[].outer * keep[lv] * slot[].inner
    var shape = _shape_with(slot, keep[1])
    # a tree in slots: the levels above the leaves and the signal are slots too, read and written where they lie
    var there = slot[].there()
    var scratch = List[Float32](unsafe_uninit_length=0 if there else scratch_words)
    var recon = List[Float32](unsafe_uninit_length=0 if there else shape[0] * shape[1])
    var scratch_there = List[ArcPointer[MemberLeft]]()
    var recon_there = List[ArcPointer[MemberLeft]]()
    var coeffs_at: Int
    var scratch_at: Int
    var recon_at: Int
    var on = 0
    if there:
        scratch_there = _kept(member_handoff_new(call[].route, 1, max(scratch_words, 1)))
        recon_there = _kept(member_handoff_new(call[].route, shape[0], shape[1]))
        coeffs_at = _raw(slot[].coeffs_there)
        scratch_at = _raw(scratch_there)
        recon_at = _raw(recon_there)
        on = SIG_ON_X | SIG_ON_STATE | SIG_ON_ANSWER
    else:
        coeffs_at = Int(slot[].coeffs.unsafe_ptr())
        scratch_at = Int(scratch.unsafe_ptr())
        recon_at = Int(recon.unsafe_ptr())
    var words = List[Int64]()
    var length = slot[].lengths[maxlevel]
    for lv in range(maxlevel, 0, -1):  # driver-loop: over the levels, bottom up
        var in_node = slot[].outer * length * slot[].inner
        var out_node = slot[].outer * keep[lv] * slot[].inner
        for i in range(1 << (lv - 1)):  # driver-loop: over the level's sibling pairs
            var a_addr: Int
            var d_addr: Int
            if lv == maxlevel:
                a_addr = coeffs_at + 4 * _node_place(slot, lv, 2 * i)
                d_addr = coeffs_at + 4 * _node_place(slot, lv, 2 * i + 1)
            else:
                a_addr = scratch_at + 4 * (at[lv + 1] + (2 * i) * in_node)
                d_addr = scratch_at + 4 * (at[lv + 1] + (2 * i + 1) * in_node)
            var y_addr = recon_at if lv == 1 else scratch_at + 4 * (at[lv] + i * out_node)
            var w = _program(words, SIG_OP_IDWT | on, a_addr, y_addr, Int(rec_lo.unsafe_ptr()), Int(rec_hi.unsafe_ptr()),
                             slot[].outer, slot[].inner, length, keep[lv], flen)
            words[w + 5] = Int64(d_addr)
            if slot[].mode == SIG_EXT_PERIODIZATION:  # the one mode with a reconstruction of its own (lane w768a)
                words[w + 12] = Int64(SIG_EXT_PERIODIZATION)
            words[w + 13] = Int64(length)
        length = keep[lv]
    _run(call, words)
    _ = len(scratch)  # read and written by the programs above: keep the buffers alive past the RUN
    _ = len(scratch_there)
    _ = len(rec_lo)
    _ = len(rec_hi)
    slot[].recon_rows = shape[0]
    slot[].recon_cols = shape[1]
    if update:
        # the result becomes the data and the reconstruction block answers it (one owner, no copy)
        if there:
            slot[].data_there = recon_there^
        slot[].data = recon^
        slot[].data_rows = shape[0]
        slot[].data_cols = shape[1]
        slot[].recon = List[Float32]()
        slot[].recon_is_data = True
    else:
        if there:
            slot[].recon_there = recon_there^
        slot[].recon = recon^
        slot[].recon_is_data = False


def _wp_export_there(slot: _Slot, call: _Call, block: Int) raises -> Bool:
    """`_wp_export` of a block of float32 rows that lies in one of the state's slots (`_shown`); False, and nothing done, for
    a block of names and numbers, and for one that no call has made yet, which `_wp_export` answers or refuses."""
    if (block == SIGNAL_BLOCK_SAMPLES or (block == WP_BLOCK_NODE and slot[].node_level == 0)
            or (block == WP_BLOCK_RECONSTRUCTION and slot[].recon_rows > 0 and slot[].recon_is_data)):
        _shown(call, slot[].data_there.copy(), slot[].data_rows, slot[].data_cols, slot[].data)
    elif block == WP_BLOCK_LEVEL and slot[].level >= 1:
        _shown(call, slot[].level_there.copy(), 1 << slot[].level, _node_words(slot, slot[].level), slot[].level_rows)
    elif block == WP_BLOCK_NODE and slot[].node_level > 0:
        var shape = _shape_with(slot, slot[].lengths[slot[].node_level])
        _shown(call, slot[].node_there.copy(), shape[0], shape[1], slot[].node_rows)
    elif block == WP_BLOCK_RECONSTRUCTION and slot[].recon_rows > 0:
        _shown(call, slot[].recon_there.copy(), slot[].recon_rows, slot[].recon_cols, slot[].recon)
    elif block == WP_BLOCK_COEFFS and len(slot[].coeffs_there) > 0:
        var words = slot[].coeffs_there[0][].slot.cols
        _shown(call, slot[].coeffs_there.copy(), 1, words, slot[].coeffs)
    else:
        return False
    return True


def _wp_export(slot: _Slot, call: _Call, block: Int) raises:
    if not slot[].fitted:
        _wp_unfitted()
    if slot[].there() and _wp_export_there(slot, call, block):
        return
    if block == SIGNAL_BLOCK_SAMPLES:
        call[].dst = MemberMatrix(Int(slot[].data.unsafe_ptr()), slot[].data_rows, slot[].data_cols, MEMBER_F32)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == WP_BLOCK_LEVEL or block == WP_BLOCK_LEVEL_INDEX:
        var level = slot[].level
        if level < 1:
            raise Error("ValueError: WaveletPacket: call get_level(level) first")
        var count = 1 << level
        if block == WP_BLOCK_LEVEL_INDEX:
            call[].dst = MemberMatrix(Int(slot[].level_index.unsafe_ptr()), 1, count, MEMBER_I64)
        elif slot[].level_freq:
            call[].dst = MemberMatrix(Int(slot[].level_rows.unsafe_ptr()), count, _node_words(slot, level), MEMBER_F32)
        else:
            call[].dst = MemberMatrix(_node_address(slot, level, 0), count, _node_words(slot, level), MEMBER_F32)
    elif block == WP_BLOCK_NODE:
        var level = slot[].node_level
        if level < 0:
            raise Error("ValueError: WaveletPacket: call __getitem__(path) first")
        if level == 0:
            call[].dst = MemberMatrix(Int(slot[].data.unsafe_ptr()), slot[].data_rows, slot[].data_cols, MEMBER_F32)
        else:
            var shape = _shape_with(slot, slot[].lengths[level])
            call[].dst = MemberMatrix(_node_address(slot, level, slot[].node_index), shape[0], shape[1], MEMBER_F32)
    elif block == WP_BLOCK_LEVEL_PATHS:
        # lane wiring-rows (parity-main G12 W8): each row's path ('a' 0, 'd' 1, the first character the most
        # significant bit of its natural index), NUL-ended, in the rows' order: the nodes' `path` (their node_name the
        # last character, level the length), made once per export from the level's indexes
        var level = slot[].level
        if level < 1:
            raise Error("ValueError: WaveletPacket: call get_level(level) first")
        var count = len(slot[].level_index)
        slot[].level_paths = List[UInt8](unsafe_uninit_length=count * (level + 1))
        var at = 0
        for i in range(count):  # driver-loop: over the level's nodes (their paths, metadata)
            var index = Int(slot[].level_index[i])
            for k in range(level - 1, -1, -1):  # small-loop(the path's characters: its level)
                slot[].level_paths[at] = UInt8(100) if ((index >> k) & 1) != 0 else UInt8(97)
                at += 1
            slot[].level_paths[at] = UInt8(0)
            at += 1
        call[].dst = MemberMatrix(Int(slot[].level_paths.unsafe_ptr()), 1, len(slot[].level_paths), 5)
    elif block == WP_BLOCK_NODE_PATH:
        var level = slot[].node_level
        if level < 0:
            raise Error("ValueError: WaveletPacket: call __getitem__(path) first")
        slot[].node_path = List[UInt8](unsafe_uninit_length=level + 1)
        for k in range(level):  # small-loop(the path's characters: its level)
            slot[].node_path[k] = UInt8(100) if ((slot[].node_index >> (level - 1 - k)) & 1) != 0 else UInt8(97)
        slot[].node_path[level] = UInt8(0)
        call[].dst = MemberMatrix(Int(slot[].node_path.unsafe_ptr()), 1, level + 1, 5)  # TEXT (SCHEMA_DTYPE_TEXT)
    elif block == WP_BLOCK_RECONSTRUCTION:
        if slot[].recon_rows <= 0:
            raise Error("ValueError: WaveletPacket: call reconstruct() first")
        var words = Int(slot[].data.unsafe_ptr()) if slot[].recon_is_data else Int(slot[].recon.unsafe_ptr())
        call[].dst = MemberMatrix(words, slot[].recon_rows, slot[].recon_cols, MEMBER_F32)
    elif block == WP_BLOCK_COEFFS:
        # rt4r2-rest: the fit's coefficients as they are kept (module note: level L's 2**L nodes at offsets[L], each
        # outer x n_L x inner words); maxlevel 0 has none (1 x 0). A view: no copy, nothing on fit or the queries
        call[].dst = MemberMatrix(Int(slot[].coeffs.unsafe_ptr()), 1, len(slot[].coeffs), MEMBER_F32)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a WaveletPacket member has no fitted block " + String(block))


# ---------------------------------------------------------------- the entry


def _export(slot: _Slot, call: _Call) raises:
    """A view of one block the slot owns (valid until its next fit, call, import or free). By index: 0 the samples
    / data, 1 Pelt's breakpoints or WaveletPacket's SCALARS."""
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        return  # nothing borrowed: the state copies X at fit
    var block = call[].block
    # lane w19-core: a WaveletPacket's walk carries its coefficients too (index 2: the tree as edited, which `_wp_import`
    # reads back); Pelt's stays two blocks
    var count = 2 if slot[].kind == SIGNAL_KIND_PELT else 3
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a signal member has " + String(count) + " fitted blocks")
        if block == 0:
            block = SIGNAL_BLOCK_SAMPLES
        elif block == 2:
            block = WP_BLOCK_COEFFS
        else:
            block = SIGNAL_BLOCK_BREAKPOINTS if slot[].kind == SIGNAL_KIND_PELT else MEMBER_BLOCK_SCALARS
    if slot[].kind == SIGNAL_KIND_PELT:
        if ((call[].flags & MEMBER_BLOCK_BY_INDEX) != 0 and block == SIGNAL_BLOCK_BREAKPOINTS
                and len(slot[].breakpoints) < 1):
            # the save walk of a Pelt that is fitted but has not predicted: an empty breakpoints block (1 x 0), so
            # the state can be saved and restored; a request for the block BY NAME is still refused until predict
            call[].dst = MemberMatrix(Int(slot[].samples.unsafe_ptr()), 1, 0, MEMBER_I64)
        else:
            _pelt_export(slot, call, block)
    else:
        _wp_export(slot, call, block)
    call[].block = block
    call[].out_cols = count


def _signal_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        var kind = -1
        if call[].state != 0:
            kind = _Slot(unsafe_from_address=_STORE.lookup(call[].state))[].kind
        # a fit given its X in a hand-off slot keeps a copy of it in a slot of the state's own (`data_there`), which its
        # later calls read there
        var there = MEMBER_DEVICE_X_FIT if member_handoff_route(call[].route) else 0
        if kind == SIGNAL_KIND_WAVELET_PACKET:
            # its data is float32, as the door admits it (`_signal`: "<f4"): the core's cast stays. MEMBER_CAN_IMPORT
            # (lane w19-core): the state walk read back (`_wp_import`)
            return MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_IGNORES_Y | there
        if kind == SIGNAL_KIND_PELT:
            # the float64 signal read as given (`_X_AS_GIVEN`, `_pelt_fit`)
            return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_IGNORES_Y
                    | _X_AS_GIVEN | there)
        # the family's union (no state): every kind's operations; not `_X_AS_GIVEN`, which is kind-exact (the core
        # reads the state's own mask, core/member_host_door.mojo `member_host_mask(plan, state)`)
        return MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_IGNORES_Y
    if operation == MEMBER_OP_NEW:
        if call[].params == 0 or call[].param_count < 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a signal member takes its parameter words (word 0 the kind: 0 Pelt, 1 "
                + "WaveletPacket)")
        call[].state = _mint(_Words(unsafe_from_address=call[].params), call[].param_count)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # Pelt.predict: int64 breakpoints (a RESULT: its count is known after the call); WaveletPacket's queries
        # are RESULTs too (not sized here: core/member_host_door.mojo sizes no X-less method)
        call[].out_cols = 1
        call[].classes = 0
        if call[].flags == MEMBER_OP_PREDICT:
            call[].out_dtype = MEMBER_I64
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    var query = call[].block if (call[].flags & MEMBER_FAMILY_QUERY) != 0 else -1
    if operation == MEMBER_OP_FIT:
        if slot[].kind == SIGNAL_KIND_PELT:
            _pelt_fit(slot, call)
        else:
            _wp_fit(slot, call)
    elif operation == MEMBER_OP_PREDICT and slot[].kind == SIGNAL_KIND_PELT and query < 0:
        _pelt_predict(slot, call)
    elif operation == MEMBER_OP_PREDICT and slot[].kind == SIGNAL_KIND_WAVELET_PACKET and query == WP_GET_LEVEL:
        _wp_get_level(slot, call)
    elif operation == MEMBER_OP_PREDICT and slot[].kind == SIGNAL_KIND_WAVELET_PACKET and query == WP_NODE:
        _wp_node(slot, call)
    elif operation == MEMBER_OP_PREDICT and slot[].kind == SIGNAL_KIND_WAVELET_PACKET and query == WP_RECONSTRUCT:
        _wp_reconstruct(slot, call)
    elif operation == MEMBER_OP_PREDICT and slot[].kind == SIGNAL_KIND_WAVELET_PACKET and query == WP_SET_NODE:
        _wp_set_node(slot, call)  # lane doors-data D3
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT and slot[].kind == SIGNAL_KIND_PELT:
        _pelt_import(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _wp_import(slot, call)  # lane w19-core
    else:
        member_unsupported(String(_PELT) if slot[].kind == SIGNAL_KIND_PELT else String(_WP), operation)
    return 0


def signal_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                     result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the Signal family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _Call(unsafe_from_address=address)
        # (no test of an X in a slot: a host X is not tested here either)
        var handed = MemberHanded(call, operation, "signal", True, True)
        var word = 0
        try:
            word = _signal_member(operation, address)
        finally:
            handed.close(call)
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # has its lock, the signal entries are API tables published once; no other state is reached. So its C
            # calls take no process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
