# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE VERIFY THROUGH THE C FUNCTIONS (lane w110-verify-c-interface, finished by lane w110f-verify-c-interface,
2026-12-14; Andrew: "verify tests at the C INTERFACE, in ONE fit per lane"; AGENTS.md part 2 "All testing is in verify,
at the C interface"; docs/plans/VERIFY_THROUGH_THE_PUBLIC_FUNCTIONS.md). A verify lane hands its inputs over AS A CALLER
DOES (raw arrays with rows, cols and dtype words; settings as the named-value arrays of capi/mojolearn_core.h "NAMED
VALUES"; earlier states as handles; a method's arrays as its array block) to THE EXPORTED C FUNCTIONS every adapter
calls, so the lane's digest proves the C layer's decoding (capi/mojolearn_core_capi.mojo `_c_named`,
`_call_named_body`'s views and words, `_c_views`, the array block) AND the core together, on the column.
core/verify_run.mojo calls the wrappers below for EVERY step of EVERY lane: the verify has one path.

THE ENTRIES (VERIFY_C_*, in the slot's order): mojolearn_estimator_new_named / _new_with_handles (a construction),
mojolearn_member_fit (a plain fit), mojolearn_member_digest, mojolearn_member_free, mojolearn_function_call,
mojolearn_result_free, mojolearn_estimator_grid, mojolearn_member_call_named (a method call, a fit given handles, an
array block or a fit output), mojolearn_estimator_set_params, mojolearn_model_save, mojolearn_model_load_as,
mojolearn_result_digest, mojolearn_estimator_get_param / _param_names / _get_param_sizes / _get_param_items (a lane's
get_params reads), mojolearn_estimator_attribute (a TEXT attribute a lane's value names), mojolearn_state_save /
mojolearn_state_load (the saved state's round trip of a class with no model file) and (2026-12-15)
mojolearn_estimator_attribute_shape_n (a fit-only lane's fitted attributes' run-time shapes: descriptors only),
mojolearn_estimator_present (core/estimator_form.mojo), (lane w657, 2026-12-23) mojolearn_function_find (the
single-cell workflow's function steps, formats/single_cell_exec.mojo). (Lane w691: audit w683a's 24th entry,
mojolearn_dlpack_describe, left with the export: a function lane's array handed through DLPack goes to
mojolearn_function_call AS THE TENSOR ITSELF, VERIFY_C_LAYOUT_DLPACK in its dtype word, lowered by the call's entry:
core/verify_types.mojo VERIFY_ARRAY_DLPACK, core/verify_run.mojo `_dlpack_in`.) mojolearn_estimator_notice (lane w708a:
a function form's warnings) and mojolearn_function_describe / _output (lane w877: what a Session's function node asks
of the function it calls, autograd/function_node.mojo), and (lane w880) the C root's inside entry that says which of its
arrays the function reads on the device. mojolearn_estimator_method / _method_output and mojolearn_member_used (lane
w887: what a Session's estimator node asks, autograd/member_node.mojo).

WHERE THE ENTRIES COME FROM (the layering: only capi/ imports capi/, and core/verify_run.mojo is core, compiled into
the front). The C root PUBLISHES the addresses of its own entries into THIS library's slot (capi/mojolearn_core_capi.mojo
`verify_publish_c_entries`, run where the library is loaded: the handshake mojolearn_core_abi_version, which every
adapter calls first and which a library opened beside another one is asked (core/column_forward.mojo `_open`); and, for
a caller that made none, by mojolearn_function_find, mojolearn_verify_run and mojolearn_verify_multi_gpu; lane w878: no
published entry reaches any of the four, so none reaches the taking of its own address), the same mechanism
core/member_late_entry.mojo uses for the late-bound member entries, and the calls go through those addresses with the C
entries' own words (core/column_forward.mojo `column_call*`, the form
the CPU column's forward uses). So the core imports nothing of capi/, and in a SPLIT library the addresses are the
FRONT's entries, whose calls reach a lane's family through the front's resolver and seams exactly as a caller's call
does (the evidence unit, which compiles this module too, reads the same slot by its name). A process whose image holds
no C root never published the table: every wrapper refuses in words (no core fallback), so every lane of such a
program reads REFUSED with those words until it publishes.

THE SLOT. One process-wide named slot per (vendor, numeric mode) of the library (core/shared_slot.mojo: a name is
shared by every module of the process, so a CPU and a GPU library, or an identical and a fast one, each keep their own
entries and never call another library's), as core/member_late_entry.mojo keeps them. Written with release stores,
read with acquire loads, no lock: the words are written once per library per process (a repeated publication, also a
concurrent one from a second thread, writes the same words), the FIRST word last, so a reader that sees it published
sees every entry.

THE NAMED VALUES (`_CNamed`): a call's keys and core `SchemaValue`s in the C form the entries decode, value kind by
value kind, the inverse of capi `_c_named_into` (the form src/mojo_api/capi_pack.mojo `CNamed` writes for the Mojo
adapter; restated here for the core's own SchemaValue, because the core cannot import an adapter). A value's elements
are passed BY ADDRESS (its numbers, exact words, handles, node words: the caller keeps the values alive and unchanged
until the entry returns); only texts are laid out (each needs its NUL). The kinds the verify tables hold
(core/verify_decode.mojo `verify_value_decode`) all have a form; ESTIMATOR / ESTIMATOR_LIST values carry the handles
of states the lane made. A value with no C form (a NUMBERS tuple the C decoder caps at 4096 doubles, a LENT view, a
kind no table holds) is refused in words naming the lane's value: no caller can hand it over either.

THREADS. A wrapper is one C call on the calling thread; the C entry takes the locks a caller's call takes
(core/process_lock.mojo: the process lock for a kind without MEMBER_GIL_FREE, re-entrant on the verify's own thread,
which holds it; nothing for a GIL_FREE kind, which is what a verify pool lane and the loopback peer's thread call).
The last refusal is the calling thread's (core/last_error.mojo).

COST: nothing on any other path (the verify, the function forms, the workflow and the function nodes call these; the C
root's publication is one slot fetch and one acquire load per handshake or function lookup once published). Per lane:
one construction, one fit, one digest and one free
through the C entries (or one function call; a method call's lane one call more), plus the C decoding of the lane's
few values and its tiny arrays. Serial by nature per call: each wrapper is one C call of one lane; the lanes
themselves run on the verify's pool (core/core_verify.mojo PARALLEL PLAN).
"""
from std.atomic import Atomic, Ordering
from std.memory import bitcast, unsafe_memcpy
from core.shared_slot import SharedSlot
from core.member_route_rule import MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
    SCHEMA_VALUE_BYTES, SCHEMA_INTEGERS_BOOLS,
)
from core.last_error import last_error_get
from core.verify_types import VerifySide  # `verify_c_folds`
from core.column_forward import (
    column_call2, column_call3, column_call5, column_call6, column_call8, column_call9, column_call10, column_call11,
    column_call23, column_call27, column_call36,
)
from core.column_forward import column_call4  # lane w1043: mojolearn_result_dlpack
from core.column_forward import column_call7  # lane w877: mojolearn_function_describe
from core.column_forward import column_call13  # lane w887: mojolearn_estimator_method

comptime _WORDS = "mojolearn core verify: "

# ---- the C entries' types (every word an int64 or an address; capi/mojolearn_core.h), for the C root's publication

comptime VerifyC1 = def(Int) thin abi("C") -> Int
comptime VerifyC2 = def(Int, Int) thin abi("C") -> Int
comptime VerifyC3 = def(Int, Int, Int) thin abi("C") -> Int
comptime VerifyC4 = def(Int, Int, Int, Int) thin abi("C") -> Int
comptime VerifyC5 = def(Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime VerifyC6 = def(Int, Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime VerifyC7 = def(Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime VerifyC8 = def(Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime VerifyC9 = def(Int, Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime VerifyC10 = def(Int, Int, Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime VerifyC11 = def(Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime VerifyC13 = def(Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime VerifyC23 = def(
    Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int,
    Int,
) thin abi("C") -> Int
comptime VerifyC27 = def(
    Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int,
    Int, Int, Int, Int, Int,
) thin abi("C") -> Int
comptime VerifyC36 = def(
    Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int,
    Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int,
) thin abi("C") -> Int

#: The published entries, in the slot's order (capi/mojolearn_core_capi.mojo `verify_publish_c_entries` writes them).
comptime VERIFY_C_NEW_NAMED = 0  # mojolearn_estimator_new_named (VerifyC10)
comptime VERIFY_C_NEW_WITH_HANDLES = 1  # mojolearn_estimator_new_with_handles (VerifyC11)
comptime VERIFY_C_FIT = 2  # mojolearn_member_fit (VerifyC27)
comptime VERIFY_C_DIGEST = 3  # mojolearn_member_digest (VerifyC5)
comptime VERIFY_C_FREE = 4  # mojolearn_member_free (VerifyC2)
comptime VERIFY_C_FUNCTION_CALL = 5  # mojolearn_function_call (VerifyC23)
comptime VERIFY_C_RESULT_FREE = 6  # mojolearn_result_free (VerifyC1)
comptime VERIFY_C_GRID = 7  # mojolearn_estimator_grid (VerifyC10)
comptime VERIFY_C_CALL_NAMED = 8  # mojolearn_member_call_named (VerifyC36)
comptime VERIFY_C_SET_PARAMS = 9  # mojolearn_estimator_set_params (VerifyC9)
comptime VERIFY_C_MODEL_SAVE = 10  # mojolearn_model_save (VerifyC5)
comptime VERIFY_C_MODEL_LOAD_AS = 11  # mojolearn_model_load_as (VerifyC6)
comptime VERIFY_C_RESULT_DIGEST = 12  # mojolearn_result_digest (VerifyC5)
comptime VERIFY_C_GET_PARAM = 13  # mojolearn_estimator_get_param (VerifyC9)
comptime VERIFY_C_PARAM_NAMES = 14  # mojolearn_estimator_param_names (VerifyC6)
comptime VERIFY_C_GET_PARAM_SIZES = 15  # mojolearn_estimator_get_param_sizes (VerifyC5)
comptime VERIFY_C_GET_PARAM_ITEMS = 16  # mojolearn_estimator_get_param_items (VerifyC11)
comptime VERIFY_C_ATTRIBUTE = 17  # mojolearn_estimator_attribute (VerifyC9)
comptime VERIFY_C_STATE_SAVE = 18  # mojolearn_state_save (VerifyC5)
comptime VERIFY_C_STATE_LOAD = 19  # mojolearn_state_load (VerifyC6)
# (2026-12-15) a fit-only lane's fitted attributes, their descriptor only (core/verify_run.mojo `_attributes_judge`)
comptime VERIFY_C_ATTRIBUTE_SHAPE = 20  # mojolearn_estimator_attribute_shape_n (VerifyC6)
# lane w520-s3a (2026-12-20): an attribute as presented, as a RESULT (core/estimator_form.mojo, the estimators' function
# forms, reads their fitted answers through it from inside a unit)
comptime VERIFY_C_PRESENT = 21  # mojolearn_estimator_present (VerifyC3)
# lane w657 (2026-12-23, task L9): a function's id by its public path, for the single-cell workflow the core executes
# (formats/single_cell_exec.mojo calls the workflow's functions, neighbors_graph, spatial_autocorr, ..., from inside a
# unit, which compiles no function table: the id is the FRONT's answer, as every caller finds it)
comptime VERIFY_C_FUNCTION_FIND = 22  # mojolearn_function_find (VerifyC2)
# (lane w691: entry 23, mojolearn_dlpack_describe, deleted with the export; the slot's name moved to V5)
# lane w708a: a fitted state's warnings as text (core/estimator_form.mojo `notices`: ridge_regression warns as Ridge does)
comptime VERIFY_C_NOTICE = 23  # mojolearn_estimator_notice (VerifyC8)
# lane w877 (2026-12-25): a Session's function node (autograd/function_node.mojo) calls a public function from inside
# the nnsession unit, which compiles no function table. What it must know of the function beyond the call is the
# FRONT's answer, as every caller reads it: how many visible outputs it has and on which devices this library runs it
# (mojolearn_function_describe), and each visible output's name and kind (mojolearn_function_output). Once per function
# per session, never per call
comptime VERIFY_C_FUNCTION_DESCRIBE = 24  # mojolearn_function_describe (VerifyC7)
comptime VERIFY_C_FUNCTION_OUTPUT = 25  # mojolearn_function_output (VerifyC8)
# lane w880: in which dtypes a function reads one of its arrays where it lies on the device (the C root's inside entry
# `_function_reads_inside`, no export: a caller asks nothing, its device tensor is taken or refused by the call)
comptime VERIFY_C_FUNCTION_READS = 26  # (VerifyC3)
# lane w885: a function's signature as its reference writes it, which a Session binds a call's arguments by (the C root's
# inside entry `_function_signature_inside`, no export). Once per function per session
comptime VERIFY_C_FUNCTION_SIGNATURE = 27  # (VerifyC5)
# lane w887 (2026-12-25): a Session's ESTIMATOR node (autograd/member_node.mojo) asks what a method is (its operation,
# fit output, query and inputs) and what it answers, once per node per session, and where a state it made runs, once
# per state
comptime VERIFY_C_ESTIMATOR_METHOD = 28  # mojolearn_estimator_method, and which outputs are new states (VerifyC13)
comptime VERIFY_C_METHOD_OUTPUT = 29  # mojolearn_estimator_method_output (VerifyC8)
comptime VERIFY_C_MEMBER_USED = 30  # mojolearn_member_used (VerifyC5)
# and, in a device session, whether a state reads its X on the device (`_member_reads_inside`, no export)
comptime VERIFY_C_MEMBER_READS = 31  # (VerifyC5)
# and the class of a state another state answered (best_estimator_; `_state_class_inside`)
comptime VERIFY_C_STATE_CLASS = 32  # mojolearn_estimator_class (VerifyC5)
# lane w897: whether a path names a class or a member of one, and the arguments it takes by position, once per path per
# session (`_member_signature_inside`, no export)
comptime VERIFY_C_MEMBER_SIGNATURE = 33  # (VerifyC5)
# lane w1043: a RESULT's device field handed out as a DLPack tensor, and that tensor's deleter called, as a caller of a
# Program's run on device arrays does (core/verify_run.mojo `_device_answer`)
comptime VERIFY_C_RESULT_DLPACK = 34  # mojolearn_result_dlpack (VerifyC4)
comptime VERIFY_C_DLPACK_FREE = 35  # mojolearn_dlpack_free (VerifyC2)
# audit w1073a: the explicit folds a make is given (a verify test's make "folds"), as a caller gives them
comptime VERIFY_C_FOLDS = 36  # mojolearn_estimator_folds (VerifyC6)
# lane w1382 (lane w1351's T1): a Session's function node makes the same call at every step. The C root's inside entry
# `_function_call_kept_inside` is mojolearn_function_call's body for it (no dsts), with one word of the caller's in
# which the root keeps the call's named values DECODED after the node's first call, and `_function_kept_free_inside`
# frees what that word names. No export: a caller of the library calls mojolearn_function_call
comptime VERIFY_C_FUNCTION_CALL_KEPT = 37  # (VerifyC23)
comptime VERIFY_C_FUNCTION_KEPT_FREE = 38  # (VerifyC1)
comptime VERIFY_C_ENTRIES = 39
#: the kept word of a call whose values the C root decodes at every call (capi `_KEPT_NONE`, asserted equal there)
comptime VERIFY_C_KEPT_NONE = 1

#: The C interface's words this module writes (capi/capi_abi.mojo and capi/mojolearn_core.h; restated so the core
#: imports nothing of capi/: the C root asserts each equal to its own in `verify_publish_c_entries`).
comptime VERIFY_C_OK = 0  # CAPI_OK
comptime VERIFY_C_NOTICED = 3  # CAPI_NOTICED: a success that left a warning
comptime VERIFY_C_VALUE_INTEGERS = 11  # CAPI_VALUE_INTEGERS
comptime VERIFY_C_VALUE_TEXTS = 12  # CAPI_VALUE_TEXTS
comptime VERIFY_C_VALUE_TEXT_COLUMN = 19  # CAPI_VALUE_TEXT_COLUMN (lane w663, L2)
comptime VERIFY_C_VALUE_TREE = 16  # CAPI_VALUE_TREE
comptime VERIFY_C_VALUE_BYTES = 15  # CAPI_VALUE_BYTES
comptime VERIFY_C_VALUE_BOOLS = 128  # CAPI_VALUE_BOOLS
#: lane w560-array-params: or-ed into an ARRAY / INTEGERS kind, tuples[i] is a `mojolearn_strided` descriptor (a shaped
#: verify value: core/verify_decode.mojo `_shaped_value`)
comptime VERIFY_C_VALUE_STRIDED = 64  # CAPI_VALUE_STRIDED
#: lane w691: MOJOLEARN_LAYOUT_DLPACK, an array's dtype word when its address is a DLPack managed tensor (the direct form;
#: core/dlpack_in.mojo DLPACK_LAYOUT_DLPACK), a function lane's VERIFY_ARRAY_DLPACK array
comptime VERIFY_C_LAYOUT_DLPACK = 32768
#: lane w1043: MOJOLEARN_ARRAY_INOUT beside it: an array the call writes (a Program's run given its own output arrays)
comptime VERIFY_C_ARRAY_INOUT = 512
#: the descriptor's words (capi/mojolearn_core.h `mojolearn_strided`: data, dtype, rank, unit, flags, count, eight
#: extents, eight byte strides)
comptime _STRIDED_WORDS = 22
comptime VERIFY_C_X_STEPS_SHIFT = 16  # CAPI_X_STEPS_SHIFT: X's step count in a fit's or a call's flags
comptime VERIFY_C_DTYPE_TEXT = 5  # SCHEMA_DTYPE_TEXT (MOJOLEARN_DTYPE_TEXT): a TEXT attribute's dtype word
#: MOJOLEARN_DEVICE_DEFAULT (capi/mojolearn_core.h; core/member_route_rule.mojo MEMBER_ROUTE_DEVICE_DEFAULT): a model
#: file is loaded on this library's column
comptime VERIFY_C_DEVICE_DEFAULT = 2
comptime VERIFY_C_DEVICE_CPU = 1
#: The reserved INT keyword of a named fit: its class count (capi `_take_classes`; y holds int32 codes 0 .. count-1)
comptime VERIFY_C_CLASSES_KEYWORD = "__classes__"
#: The C decoder's caps (capi `_c_named_into`): a NUMBERS tuple, an ARRAY / DICT / INTEGERS / BYTES value
comptime _NUMBERS_MAX = 4096
comptime _ELEMENTS_MAX = 16777216


struct VerifyCEntries(Defaultable, Movable):
    """The published C entries of one library: `words[k]` the address of entry k (VERIFY_C_*), 0 until published."""
    var words: List[Int64]

    def __init__(out self):
        # side-effect free (core/shared_slot.mojo FIRST CREATION: the init may run more than once)
        self.words = List[Int64](length=VERIFY_C_ENTRIES, fill=Int64(0))


# (the trailing V2, 2026-12-15: the table holds 21 entries; a build of 20 keeps its own slot, never this one. The
# trailing V3, lane w657 2026-12-23: 23 entries, mojolearn_function_find added; a build of 22 keeps its V2 slot. The
# trailing V4, audit w683a: 24 entries, mojolearn_dlpack_describe added; a build of 23 keeps its V3 slot. The trailing
# V5, lane w691: 23 entries again, mojolearn_dlpack_describe deleted; a build of 24 keeps its V4 slot. The trailing V6,
# lane w708a: 24 entries, mojolearn_estimator_notice added; a build of 23 keeps its V5 slot. The trailing V7, lane w877:
# 26 entries, mojolearn_function_describe and mojolearn_function_output added; a build of 24 keeps its V6 slot. The
# trailing V8, lane w880: 27 entries, `_function_reads_inside` added; a build of 26 keeps its V7 slot. The trailing V9,
# lane w885: 28 entries, `_function_signature_inside` added; a build of 27 keeps its V8 slot. The
# trailing V10, lane w887: 33 entries, what a Session's estimator node asks added; a build of 28 keeps its V9 slot. The
# trailing V11, lanes w897 and w898: 34 entries, `_member_signature_inside` added; a build of 33 keeps its V10 slot: lane
# w897's patch added the entry under the V10 names, which a table of 33 would have shared. The trailing V12, lane w1043:
# 36 entries, mojolearn_result_dlpack and mojolearn_dlpack_free added; a build of 34 keeps its V11 slot. The trailing
# V13, audit w1073a: 37 entries, mojolearn_estimator_folds added; a build of 36 keeps its V12 slot. The trailing V14,
# lane w1382: 39 entries, `_function_call_kept_inside` and `_function_kept_free_inside` added; a build of 37 keeps its
# V13 slot)
comptime _V0M0 = SharedSlot[VerifyCEntries, "MojolearnVerifyCEntriesV0M0V14", 1]
comptime _V0M1 = SharedSlot[VerifyCEntries, "MojolearnVerifyCEntriesV0M1V14", 1]
comptime _V1M0 = SharedSlot[VerifyCEntries, "MojolearnVerifyCEntriesV1M0V14", 1]
comptime _V1M1 = SharedSlot[VerifyCEntries, "MojolearnVerifyCEntriesV1M1V14", 1]
comptime _V2M0 = SharedSlot[VerifyCEntries, "MojolearnVerifyCEntriesV2M0V14", 1]
comptime _V2M1 = SharedSlot[VerifyCEntries, "MojolearnVerifyCEntriesV2M1V14", 1]
comptime _V3M0 = SharedSlot[VerifyCEntries, "MojolearnVerifyCEntriesV3M0V14", 1]
comptime _V3M1 = SharedSlot[VerifyCEntries, "MojolearnVerifyCEntriesV3M1V14", 1]

comptime _EntriesPtr = MutPointer[VerifyCEntries, MutUntrackedOrigin]
comptime _WordPtr = MutPointer[Int64, MutUntrackedOrigin]


def _slot() raises -> _EntriesPtr:
    """This library's slot (its vendor and mode are compile-time words: one branch is compiled)."""
    var at = 0
    comptime if MEMBER_ROUTE_VENDOR == 0 and MEMBER_ROUTE_MODE == 1:
        at = Int(_V0M1.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR == 0 and MEMBER_ROUTE_MODE != 1:
        at = Int(_V0M0.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR == 1 and MEMBER_ROUTE_MODE == 1:
        at = Int(_V1M1.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR == 1 and MEMBER_ROUTE_MODE != 1:
        at = Int(_V1M0.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR == 2 and MEMBER_ROUTE_MODE == 1:
        at = Int(_V2M1.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR == 2 and MEMBER_ROUTE_MODE != 1:
        at = Int(_V2M0.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR >= 3 and MEMBER_ROUTE_MODE == 1:
        at = Int(_V3M1.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR >= 3 and MEMBER_ROUTE_MODE != 1:
        at = Int(_V3M0.get_or_create_ptr())
    return _EntriesPtr(unsafe_from_address=at)


def verify_c_published() raises -> Bool:
    """Whether this library's C entries are published (one acquire load of the first word): the C root's early-out."""
    var slot = _slot()
    if len(slot[].words) < VERIFY_C_ENTRIES:
        return False  # (a slot another build of this module made shorter: `verify_c_publish` refuses it in words)
    var words = _WordPtr(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    return Int(Atomic.load[ordering=Ordering.ACQUIRE](words)) != 0


def verify_c_publish(addresses: List[Int]) raises:
    """THE PUBLICATION (the C root's `verify_publish_c_entries`: the addresses of its own exported entries, one per
    VERIFY_C_* in that order): written once per library per process (a repeat, also from a second thread at the same
    time, writes the same words). The first word is written LAST, so a reader that sees it published sees every
    entry."""
    if len(addresses) != VERIFY_C_ENTRIES:
        raise Error("RuntimeError: " + _WORDS + "the C root published " + String(len(addresses)) + " entries, the "
            + "verify calls " + String(VERIFY_C_ENTRIES))
    for j in range(VERIFY_C_ENTRIES):  # small-loop(the entries, once per publication)
        if addresses[j] == 0:
            raise Error("RuntimeError: " + _WORDS + "the C root published no address for entry " + String(j))
    var slot = _slot()
    if len(slot[].words) < VERIFY_C_ENTRIES:
        raise Error("RuntimeError: " + _WORDS + "this process holds a verify entry table of "
            + String(len(slot[].words)) + " words, made by another build of the library (this one publishes "
            + String(VERIFY_C_ENTRIES) + ")")
    var words = _WordPtr(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var left = VERIFY_C_ENTRIES
    while left > 0:  # small-loop(the entries, the first word last)
        left -= 1
        Atomic.store[ordering=Ordering.RELEASE](words.unsafe_offset(left), Int64(addresses[left]))


def _entry(which: Int) raises -> Int:
    """The published address of entry `which`, refused in words when the C root never published the table (a process
    whose image holds no C root: the verify runs through the C functions only). One slot fetch and one acquire load."""
    var slot = _slot()
    var address = 0
    if which >= 0 and which < len(slot[].words):
        var words = _WordPtr(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
        address = Int(Atomic.load[ordering=Ordering.ACQUIRE](words.unsafe_offset(which)))
    if address == 0:
        raise Error("RuntimeError: " + _WORDS + "a verify lane runs through the C library's functions, and this "
            + "process's C library published none (run the verify through mojolearn_verify_run or a verify command "
            + "of the C library)")
    return address


def _call1(address: Int, a0: Int) -> Int:
    var word = address
    var callee = Pointer(to=word).unsafe_bitcast[VerifyC1]()[]
    _ = word
    return callee(a0)


# ---- the refusal a caller reads


def verify_c_refusal() -> String:
    """The calling thread's last refusal text as a caller reads it (mojolearn_core_last_error: the slot
    core/last_error.mojo keeps, with the class word the C layer put in front). Refusal path only."""
    var length = last_error_get(0, 0)
    if length <= 0:
        return String("RuntimeError: ") + _WORDS + "a C entry refused and left no text"
    var bytes = List[UInt8](length=length + 1, fill=UInt8(0))
    _ = last_error_get(Int(bytes.unsafe_ptr()), len(bytes))
    var kept = List[UInt8](capacity=length)
    for i in range(length):  # small-loop(the bytes of one refusal text, refusal path only)
        kept.append(bytes[i])
    _ = len(bytes)  # written through its address above
    return String(StringSlice(unsafe_from_utf8=Span(kept)))


@always_inline
def _check(rc: Int) raises:
    """An entry's return word: 0, or MOJOLEARN_NOTICED (a success that left a warning) passes; any other raises the
    refusal text a caller reads. One compare per call."""
    if rc != VERIFY_C_OK and rc != VERIFY_C_NOTICED:
        raise Error(verify_c_refusal())


def _c_text(text: String) -> List[UInt8]:
    """`text`'s UTF-8 bytes and a NUL: a `const char *` for one call. Once per name passed."""
    var view = text.as_bytes()
    var n = len(view)
    var out = List[UInt8](length=n + 1, fill=UInt8(0))
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=view.unsafe_ptr(), count=n)
    return out^


def _text_of(bytes: List[UInt8], n: Int) -> String:
    """The first `n` bytes of `bytes` (a C entry's answer) as a String. Once per text read."""
    var kept = List[UInt8](capacity=max(n, 1))
    for i in range(min(n, len(bytes))):  # small-loop(one short answer's bytes)
        kept.append(bytes[i])
    return String(StringSlice(unsafe_from_utf8=Span(kept)))


# ---- the named values in the C form (capi/mojolearn_core.h "NAMED VALUES"; capi `_c_named_into`)


def verify_c_values_carried(values: List[SchemaValue], handles_ok: Bool) -> Bool:
    """Whether every value of `values` has a C form `_CNamed.add` writes and the C decoder admits: the kinds of the
    verify tables (core/verify_decode.mojo), a NUMBERS tuple of at most 4096 doubles (its exact form, INTEGERS, any
    length up to the decoder's cap), a DICT of text keys with one number per key, no LENT view; a TREE, BYTES,
    ESTIMATOR or ESTIMATOR_LIST value only where the entry takes `handles` (`handles_ok`: a construction with handles,
    a named call, a function call; never mojolearn_member_fit's keywords). A scan of the lane's few values, once per
    call that has named values."""
    for i in range(len(values)):  # small-loop(the lane's values: a few)
        ref v = values[i]
        var kind = v.kind
        if v.lent_data != 0:
            return False
        if (kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_BOOL
                or kind == SCHEMA_VALUE_TEXT or kind == SCHEMA_VALUE_NONE):
            continue
        if kind == SCHEMA_VALUE_NUMBERS:
            if len(v.exact) > 0:
                if len(v.exact) > _ELEMENTS_MAX:
                    return False
            elif len(v.numbers) > _NUMBERS_MAX:
                return False
            continue
        if kind == SCHEMA_VALUE_ARRAY:
            if len(v.numbers) > _ELEMENTS_MAX or len(v.exact) > _ELEMENTS_MAX:
                return False
            continue
        if kind == SCHEMA_VALUE_DICT:
            # text keys: the decoder reads one double per key at the values' address; numeric keys: n keys, n values
            if len(v.keys) > 0 and len(v.numbers) != len(v.keys):
                return False
            if len(v.texts) > 0 and len(v.texts) != len(v.keys):
                return False
            if len(v.keys) > _ELEMENTS_MAX or len(v.numbers) > 2 * _ELEMENTS_MAX:
                return False
            continue
        if kind == SCHEMA_VALUE_BYTES:
            if not handles_ok or len(v.exact) != len(v.texts):
                return False  # (the decoder reads one int64 length per item)
            continue
        if kind == VERIFY_C_VALUE_TREE:
            # n nodes: 2n words, n doubles, n texts (the decoder reads them by n)
            if not handles_ok or len(v.exact) != 2 * len(v.numbers) or len(v.texts) != len(v.numbers):
                return False
            continue
        if kind == SCHEMA_VALUE_ESTIMATOR or kind == SCHEMA_VALUE_ESTIMATOR_LIST:
            if not handles_ok:
                return False
            continue
        return False  # a kind the verify tables never hold (DATETIMES, CALLABLE, ...): no form written here
    return True


struct _CKeys(Movable):
    """Names as a C `const char *const *`: ONE buffer of 8-byte words sized once, the n addresses first and the names'
    bytes after them, each NUL-ended by the fill; none: nothing allocated and `keys_at` 0."""
    var n: Int
    var words: List[Int]

    def __init__(out self, names: List[String]):
        self.n = len(names)
        self.words = List[Int]()
        if self.n == 0:
            return
        var total = 0
        for i in range(self.n):  # small-loop(the call's names)
            total += names[i].byte_length() + 1
        self.words = List[Int](length=self.n + (total + 7) // 8, fill=0)
        var base = Int(self.words.unsafe_ptr())
        var at = base + 8 * self.n  # the bytes, after the addresses
        for i in range(self.n):  # small-loop(the call's names): one copy of each name's bytes, NUL-ended by the fill
            var view = names[i].as_bytes()
            var m = len(view)
            if m > 0:
                unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at),
                              src=view.unsafe_ptr(), count=m)
            self.words[i] = at
            at += m + 1

    @always_inline
    def keys_at(self) -> Int:
        return Int(self.words.unsafe_ptr()) if self.n > 0 else 0


@always_inline
def _address_f64(values: List[Float64]) -> Int:
    return Int(values.unsafe_ptr()) if len(values) > 0 else 0


@always_inline
def _address_i64(values: List[Int64]) -> Int:
    return Int(values.unsafe_ptr()) if len(values) > 0 else 0


@always_inline
def _address_int(values: List[Int]) -> Int:
    return Int(values.unsafe_ptr()) if len(values) > 0 else 0


struct _CNamed(Movable):
    """The n named values of one call in the C form (module note THE NAMED VALUES): `keys` NUL-ended, and the six
    arrays in ONE buffer of 8-byte words sized once: [kinds n | numbers n (float64 words) | integers n | texts n |
    tuples n | handles n]. `takes_handles`: some value needs an entry that takes `handles`."""
    var n: Int
    var keys: _CKeys
    var words: List[Int64]
    var text_store: List[List[UInt8]]
    var word_store: List[List[Int64]]
    var takes_handles: Bool

    def __init__(out self, keys: List[String]):
        self.n = len(keys)
        self.keys = _CKeys(keys)
        self.words = List[Int64]()
        if self.n > 0:
            self.words = List[Int64](length=6 * self.n, fill=Int64(0))
        self.text_store = List[List[UInt8]]()
        self.word_store = List[List[Int64]]()
        self.takes_handles = False

    @always_inline
    def _at(self, part: Int) -> Int:
        """The address of array `part` (0 kinds .. 5 handles); 0 for a call with no values."""
        return Int(self.words.unsafe_ptr()) + 8 * self.n * part if self.n > 0 else 0

    @always_inline
    def keys_at(self) -> Int:
        return self.keys.keys_at()

    @always_inline
    def kinds_at(self) -> Int:
        return self._at(0)

    @always_inline
    def numbers_at(self) -> Int:
        return self._at(1)

    @always_inline
    def integers_at(self) -> Int:
        return self._at(2)

    @always_inline
    def texts_at(self) -> Int:
        return self._at(3)

    @always_inline
    def tuples_at(self) -> Int:
        return self._at(4)

    @always_inline
    def handles_at(self) -> Int:
        return self._at(5)

    def _keep_bytes(mut self, var bytes: List[UInt8]) -> Int:
        """Keep `bytes` for the call; its address (moving a List moves its pointer, never its elements)."""
        var at = Int(bytes.unsafe_ptr())
        self.text_store.append(bytes^)
        return at

    def _words(mut self, var words: List[Int64]) -> Int:
        """Keep `words` (offsets, a descriptor) for the call; their address, as `_keep_bytes`."""
        var at = Int(words.unsafe_ptr())
        self.word_store.append(words^)
        return at

    def _column_offsets(mut self, items: List[String]) -> Int:
        """Lane w663 (task L2): the int64 offsets of `items` as a TEXT COLUMN's (`len(items)` + 1 of them, the first 0,
        each item's bytes after the one before: the bytes `_texts(items, False)` lays out), kept for the call."""
        var words = List[Int64](capacity=len(items) + 1)
        var at = 0
        words.append(Int64(0))
        for k in range(len(items)):  # small-loop(the items of one value, once per call)
            at += items[k].byte_length()
            words.append(Int64(at))
        return self._words(words^)

    def _texts(mut self, items: List[String], nul: Bool) -> Int:
        """Items back to back, each followed by a NUL (`nul`: a TEXTS value, a TREE's node texts) or not (BYTES, read
        by their lengths), in one buffer sized once."""
        var total = 0
        for k in range(len(items)):  # small-loop(the items of one value, once per call)
            total += items[k].byte_length() + (1 if nul else 0)
        var bytes = List[UInt8](length=max(total, 1), fill=UInt8(0))
        var base = Int(bytes.unsafe_ptr())
        var at = 0
        for k in range(len(items)):  # small-loop(the items of one value): one copy of each item's bytes
            var view = items[k].as_bytes()
            var m = len(view)
            if m > 0:
                unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=base + at),
                              src=view.unsafe_ptr(), count=m)
            at += m + (1 if nul else 0)
        return self._keep_bytes(bytes^)

    def _strided(mut self, v: SchemaValue) -> Int:
        """A shaped value's elements in its element type (the exact integers of an integer dtype, else the float64
        views; C order) and its `mojolearn_strided` descriptor over them, both kept for the call; the descriptor's
        address (lane w560-array-params). Once per such value."""
        var dtype = v.elem_dtype
        var count = len(v.numbers)
        var size = 8
        if dtype == 0 or dtype == 2 or dtype == 9:  # F32, I32, U32
            size = 4
        elif dtype == 17 or dtype == 18:  # I16, U16
            size = 2
        elif dtype == 4 or dtype == 10 or dtype == 16:  # U8, I8, BOOL
            size = 1
        var data = List[UInt8](length=max(count * size, 1), fill=UInt8(0))
        var at = Int(data.unsafe_ptr())
        var ints = len(v.exact) == count and count > 0
        for k in range(count):  # small-loop(the elements of one lane value, once per call)
            var w = v.exact[k] if ints else Int64(0)
            if dtype == 0:
                MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k] = Float32(v.numbers[k])
            elif size == 8 and not ints:
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k] = v.numbers[k]
            elif size == 8:
                MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k] = w
            elif size == 4:
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k] = Int32(w)
            elif size == 2:
                MutPointer[Int16, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k] = Int16(w)
            else:
                MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k] = Int8(w)
        var data_at = self._keep_bytes(data^)
        var words = List[Int64](length=_STRIDED_WORDS, fill=Int64(0))
        var rank = len(v.shape)
        words[0] = Int64(data_at)
        words[1] = Int64(dtype)
        words[2] = Int64(rank)
        var step = size
        for k in range(rank - 1, -1, -1):  # small-loop(the axes of one lane value: at most eight)
            words[6 + k] = Int64(v.shape[k])
            words[14 + k] = Int64(step)  # C order: the byte strides
            step *= v.shape[k]
        return self._words(words^)

    def add(mut self, i: Int, v: SchemaValue):
        """Value `v` in its C form as value `i` (capi `_c_named_into`, kind by kind; `verify_c_values_carried` said
        it has one). Never copies a value's elements: they are read through their addresses during the call."""
        var kind = v.kind
        var number = v.number
        var integer = Int64(0)
        var text = 0
        var tuple_at = 0
        var handle = 0
        if kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_BOOL:
            integer = v.integer  # the exact int64 (a BOOL is decoded from its number, 1.0 / 0.0)
        elif kind == SCHEMA_VALUE_TEXT:
            if len(v.texts) > 0:
                # lane w663 (task L2): a list of texts as every adapter sends one now, ONE TEXT COLUMN (the bytes back
                # to back, int64 offsets, width 8); a C caller's TEXTS form is the C replay's (capi/tests/
                # function_smoke.c), so both forms reach the core
                kind = VERIFY_C_VALUE_TEXT_COLUMN
                integer = Int64(len(v.texts))
                number = 8.0
                text = self._texts(v.texts, False)
                tuple_at = self._column_offsets(v.texts)
            else:
                text = self._keep_bytes(_c_text(v.text))
        elif kind == SCHEMA_VALUE_NUMBERS:
            if len(v.exact) > 0:
                kind = VERIFY_C_VALUE_INTEGERS  # exact int64 elements (a vector: numbers 0 columns)
                number = 0.0
                integer = Int64(len(v.exact))
                tuple_at = _address_i64(v.exact)
            else:
                integer = Int64(len(v.numbers))
                tuple_at = _address_f64(v.numbers)
        elif kind == SCHEMA_VALUE_ARRAY and len(v.shape) > 0 and v.elem_dtype >= 0:
            # lane w560-array-params: a SHAPED value (any rank, its own element type) as the strided descriptor an
            # adapter passes for a caller's array: an integer dtype's as INTEGERS, a float one's as ARRAY
            number = Float64(v.cols)
            integer = Int64(len(v.numbers))
            kind = (VERIFY_C_VALUE_INTEGERS if len(v.exact) > 0 else SCHEMA_VALUE_ARRAY) | VERIFY_C_VALUE_STRIDED
            tuple_at = self._strided(v)
        elif kind == SCHEMA_VALUE_ARRAY:
            number = Float64(v.cols)
            if len(v.exact) > 0:
                kind = VERIFY_C_VALUE_INTEGERS  # exact int64 elements in `cols` columns
                if v.integer == Int64(SCHEMA_INTEGERS_BOOLS):
                    kind |= VERIFY_C_VALUE_BOOLS  # a boolean mask's 0 / 1
                integer = Int64(len(v.exact))
                tuple_at = _address_i64(v.exact)
            else:
                integer = Int64(len(v.numbers))
                tuple_at = _address_f64(v.numbers)
        elif kind == SCHEMA_VALUE_DICT:
            tuple_at = _address_f64(v.numbers)
            if len(v.keys) > 0:
                integer = Int64(len(v.keys))
                var joined = String("")
                for k in range(len(v.keys)):  # small-loop(the keys of one dict value)
                    if k > 0:
                        joined += chr(31)
                    joined += v.keys[k]
                if len(v.texts) > 0:
                    joined += chr(30)  # the value texts after the record separator (a DICT with TEXT values)
                    for k in range(len(v.texts)):  # small-loop(the values of one dict value)
                        if k > 0:
                            joined += chr(31)
                        joined += v.texts[k]
                text = self._keep_bytes(_c_text(joined))
            else:
                integer = Int64(len(v.numbers) // 2)  # numeric keys: n keys then n values
        elif kind == SCHEMA_VALUE_ESTIMATOR:
            integer = v.handles[0] if len(v.handles) > 0 else v.integer
            self.takes_handles = True
        elif kind == SCHEMA_VALUE_ESTIMATOR_LIST:
            integer = Int64(len(v.handles))
            handle = _address_i64(v.handles)
            if len(v.keys) > 0:
                # lane w712: the names described with their byte count, the form every adapter sends
                kind = SCHEMA_VALUE_ESTIMATOR_LIST | VERIFY_C_VALUE_STRIDED
                var d = List[Int64](length=_STRIDED_WORDS, fill=Int64(0))
                d[0] = Int64(self._texts(v.keys, True))
                d[1] = Int64(VERIFY_C_DTYPE_TEXT)
                d[2] = 1
                var total = 0
                for k in range(len(v.keys)):  # small-loop(the names of one list value)
                    total += v.keys[k].byte_length() + 1
                d[5] = Int64(total)
                d[6] = Int64(len(v.keys))
                tuple_at = self._words(d^)
            self.takes_handles = True
        elif kind == SCHEMA_VALUE_BYTES:
            kind = VERIFY_C_VALUE_BYTES
            integer = Int64(len(v.texts))
            if len(v.texts) == 1 and v.texts[0].byte_length() > 0:
                # lane w965: one byte string (a packaged model of up to 18 MB) lent where it is, as its lengths are
                text = Int(v.texts[0].unsafe_ptr())
            else:
                text = self._texts(v.texts, False)
            handle = _address_i64(v.exact)  # the items' int64 lengths
            self.takes_handles = True
        elif kind == VERIFY_C_VALUE_TREE:
            integer = Int64(len(v.numbers))  # n nodes: 2n words, n doubles, n texts
            handle = _address_i64(v.exact)
            tuple_at = _address_f64(v.numbers)
            text = self._texts(v.texts, True)
            self.takes_handles = True
        var n = self.n
        self.words[i] = Int64(kind)
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=self.numbers_at() + 8 * i)[] = number
        self.words[2 * n + i] = integer
        self.words[3 * n + i] = Int64(text)
        self.words[4 * n + i] = Int64(tuple_at)
        self.words[5 * n + i] = Int64(handle)


def _c_named(keys: List[String], values: List[SchemaValue], handles_ok: Bool) raises -> _CNamed:
    """`keys` and `values` (one key per value) in the C form; refused in words naming the first value that has none
    (`verify_c_values_carried`). Once per call that has named values; none allocates nothing."""
    var n = len(values)
    if len(keys) != n:
        raise Error("RuntimeError: " + _WORDS + String(len(keys)) + " keys for " + String(n) + " values")
    if not verify_c_values_carried(values, handles_ok):
        var which = String("")
        for i in range(n):  # small-loop(the call's values, refusal path only)
            var one = List[SchemaValue]()
            one.append(values[i].copy())
            if not verify_c_values_carried(one, handles_ok):
                which = keys[i].copy()
                break
        raise Error("RuntimeError: " + _WORDS + "the value '" + which + "' has no form the C entry takes (a tuple of "
            + "more than " + String(_NUMBERS_MAX) + " numbers, a lent view, a state where the entry takes no handles, "
            + "or a kind no caller hands over)")
    var out = _CNamed(keys)
    for i in range(n):  # small-loop(the call's values)
        out.add(i, values[i])
    return out^


# ---- named values packed ONCE for a call that is repeated (lane w1382; lane w1351's T1 and T2)


struct VerifyCPacked(Movable):
    """A call's named values in the C form, packed ONCE for a caller that makes the same call many times: a Session's
    function node (every training step, every replay of a captured program: autograd/function_node.mojo `fn_call`) and a
    program replayed at every evaluation of a solver (usermodel/replay.mojo). Before, each call packed its keys and
    values again (`_c_named`: the keys' buffer, the six arrays' buffer, a text's bytes) for values that had not changed.

    THE CALLER'S PART: the values this was packed from are passed BY ADDRESS (`_CNamed.add`), so the caller keeps them
    alive and UNCHANGED for as long as it uses the packed form; a caller whose values change at a call (a tensor that
    stands for a value) packs for that call alone. The struct is never copied; moving it moves no buffer.

    `kept`: for a function call through `verify_c_function_call_kept`, the C root's word: 0, then the root's own
    DECODED copy of the values (so a later call reads no key and decodes no value), or VERIFY_C_KEPT_NONE where the
    root decodes these values at every call (a state among them: capi `_function_named_fixed`). Freed with this
    struct, BEFORE the packed arrays go (the root's copy may view them). `entry`: the published address of the entry
    the call goes through, read from the slot once (0: not yet), where every call looked the slot up by its name."""
    var named: _CNamed
    var kept: Int
    var entry: Int
    var packed: Bool

    def __init__(out self):
        # (no allocation: `_CNamed` of no key holds empty lists)
        self.named = _CNamed(List[String]())
        self.kept = 0
        self.entry = 0
        self.packed = False

    def __deinit__(deinit self):
        verify_c_kept_free(self.kept)


def verify_c_packed(keys: List[String], values: List[SchemaValue]) raises -> VerifyCPacked:
    """`keys` and `values` packed for the calls that take handles (a function call, a named call): `_c_named`, once.
    Refused in words naming the first value that has no C form."""
    var out = VerifyCPacked()
    verify_c_repack(out, keys, values)
    return out^


def verify_c_repack(mut packed: VerifyCPacked, keys: List[String], values: List[SchemaValue]) raises:
    """`packed` made the C form of `keys` and `values` as they are NOW (`_c_named`): for a caller whose values change
    at a call (a Session's node with a tensor for a value packs at each call, as every node did). What the root kept
    of the older values is freed first; the entry's address read once stays."""
    verify_c_kept_free(packed.kept)
    packed.kept = 0
    packed.named = _c_named(keys, values, True)
    packed.packed = True


def verify_c_kept_free(kept: Int):
    """What the C root kept under the word `kept` (`VerifyCPacked.kept`) freed through its inside entry; 0 and
    VERIFY_C_KEPT_NONE: nothing, no entry read. Never raises (a release path, as `verify_c_result_free`)."""
    if kept == 0 or kept == VERIFY_C_KEPT_NONE:
        return
    try:
        _ = _call1(_entry(VERIFY_C_FUNCTION_KEPT_FREE), kept)
    except:
        pass


# ---- the entries a lane calls


def verify_c_new(name: String, keys: List[String], values: List[SchemaValue], mut family: Int) raises -> Int:
    """Estimator `name` made by name through mojolearn_estimator_new_named (or, when a value names states or needs
    `handles`, mojolearn_estimator_new_with_handles), as a caller makes it: its state handle, the family the entry
    answered into `family` (the one every later call of the state names). Refused in the caller's words. Once per
    construction."""
    var named = _c_named(keys, values, True)
    var text = _c_text(name)
    var out = List[Int64](length=2, fill=Int64(0))  # *family, *state
    var at = Int(out.unsafe_ptr())
    var rc: Int
    if named.takes_handles:
        rc = column_call11(_entry(VERIFY_C_NEW_WITH_HANDLES), Int(text.unsafe_ptr()), named.n, named.keys_at(),
                           named.kinds_at(), named.numbers_at(), named.integers_at(), named.texts_at(),
                           named.tuples_at(), named.handles_at(), at, at + 8)
    else:
        rc = column_call10(_entry(VERIFY_C_NEW_NAMED), Int(text.unsafe_ptr()), named.n, named.keys_at(),
                           named.kinds_at(), named.numbers_at(), named.integers_at(), named.texts_at(),
                           named.tuples_at(), at, at + 8)
    _ = len(text)  # read through their addresses during the call (AGENTS.md part 6)
    _ = len(named.words)
    _ = len(named.text_store)
    _ = len(named.keys.words)
    _ = len(values)
    _check(rc)
    family = Int(out[0])
    var state = Int(out[1])
    _ = len(out)  # written through its address above
    if state == 0:
        raise Error("RuntimeError: " + _WORDS + "mojolearn_estimator_new_named answered no state for " + name)
    return state


def verify_c_fit(family: Int, state: Int, x: Int, rows: Int, cols: Int, x_dtype: Int, y: Int, y_rows: Int,
                 y_cols: Int, y_dtype: Int, weights: Int, weights_len: Int, weights_dtype: Int, classes: Int,
                 flags: Int, keys: List[String], values: List[SchemaValue]) raises:
    """mojolearn_member_fit of C state `state` as a caller fits it: X `rows` x `cols` of `x_dtype` at `x` (0: none), y
    `y_rows` x `y_cols` of `y_dtype` at `y` (0: none), `weights_len` weights of `weights_dtype` (float32 or float64)
    at `weights` (0: none), `classes` the y role word (a code count, 0, MOJOLEARN_CLASSES_LABELS or
    MOJOLEARN_CLASSES_GIVEN), `flags` 0 or MOJOLEARN_OP_PARTIAL_FIT with X's step count, the fit's keywords as named
    values (no handles: the fit entry takes none; such a fit is `verify_c_call`'s); no fit output. Refused in the
    caller's words. Once per fit."""
    var named = _c_named(keys, values, False)
    var rc = column_call27(_entry(VERIFY_C_FIT), family, state, x, rows, cols, x_dtype, y, y_rows, y_cols, y_dtype,
                           weights, weights_len, weights_dtype, classes, flags, 0, 0, 0, 0, 0, named.n,
                           named.keys_at(), named.kinds_at(), named.numbers_at(), named.integers_at(),
                           named.texts_at(), named.tuples_at())
    _ = len(named.words)  # read through their addresses during the call
    _ = len(named.text_store)
    _ = len(named.keys.words)
    _ = len(values)
    _check(rc)


def verify_c_call(family: Int, state: Int, op: Int, x: Int, rows: Int, cols: Int, x_dtype: Int, y: Int, y_rows: Int,
                  y_cols: Int, y_dtype: Int, weights: Int, weights_len: Int, weights_dtype: Int, keys: List[String],
                  values: List[SchemaValue], array_keys: List[String], datas: List[Int], ranks: List[Int64],
                  shapes: List[Int], dtypes: List[Int64], dst: Int, dst_rank: Int, dst_shape: Int, dst_dtype: Int,
                  flags: Int, value_at: Int = 0) raises -> Int:
    """mojolearn_member_call_named of C state `state` as a caller calls it: operation `op` (a method's operation; FIT
    or PARTIAL_FIT for a fit that needs this entry: keywords naming states, an array block, a fit output), X, y and
    the weights as `verify_c_fit` takes them, the keywords as named values (handles allowed), the ARRAY BLOCK as
    element addresses `datas`, ranks, extents addresses `shapes` and dtype words (each array read, or written, in
    place; 0 an absent optional array), named by `array_keys` (one name per array) or, `array_keys` empty, positional
    in the method's declared order, `flags` the method's query + 1 (a FIT: its fit output) with X's step count.
    `dst` 0: no output buffer and a RESULT asked (every output kept by the core under its name): its handle (free it
    with `verify_c_result_free`; 0 when the call kept none). `dst` not 0: ONE output buffer (output 0) of `dst_rank`
    with its extents at `dst_shape` and dtype word `dst_dtype`, written by the call, a RESULT asked beside it.
    `value_at` not 0: the 8 bytes of the call's value word (a float64, `value`) written there. Refused in the caller's
    words. Once per call."""
    var noticed = False
    return verify_c_call_noticed(family, state, op, x, rows, cols, x_dtype, y, y_rows, y_cols, y_dtype, weights,
                                 weights_len, weights_dtype, keys, values, array_keys, datas, ranks, shapes, dtypes,
                                 dst, dst_rank, dst_shape, dst_dtype, flags, value_at, noticed)


def verify_c_call_noticed(family: Int, state: Int, op: Int, x: Int, rows: Int, cols: Int, x_dtype: Int, y: Int,
                          y_rows: Int, y_cols: Int, y_dtype: Int, weights: Int, weights_len: Int, weights_dtype: Int,
                          keys: List[String], values: List[SchemaValue], array_keys: List[String], datas: List[Int],
                          ranks: List[Int64], shapes: List[Int], dtypes: List[Int64], dst: Int, dst_rank: Int,
                          dst_shape: Int, dst_dtype: Int, flags: Int, value_at: Int, mut noticed: Bool) raises -> Int:
    """`verify_c_call`, and into `noticed` whether the entry answered MOJOLEARN_NOTICED (the call left a warning, which
    `verify_c_notices` reads): lane w887, a Session's estimator node, which hands a call's warnings on."""
    var n_arrays = len(datas)
    if (len(ranks) != n_arrays or len(shapes) != n_arrays or len(dtypes) != n_arrays
            or (len(array_keys) != 0 and len(array_keys) != n_arrays)):
        raise Error("RuntimeError: " + _WORDS + "a call's array block is not one word per array")
    var named = _c_named(keys, values, True)
    var handle = _call_named(_entry(VERIFY_C_CALL_NAMED), family, state, op, x, rows, cols, x_dtype, y, y_rows, y_cols,
                             y_dtype, weights, weights_len, weights_dtype, named, array_keys, datas, ranks, shapes,
                             dtypes, dst, dst_rank, dst_shape, dst_dtype, flags, value_at, noticed)
    _ = len(values)  # read through their addresses during the call (AGENTS.md part 6)
    return handle


def verify_c_call_packed(family: Int, state: Int, op: Int, mut packed: VerifyCPacked, array_keys: List[String],
                         datas: List[Int], ranks: List[Int64], shapes: List[Int], dtypes: List[Int64],
                         flags: Int) raises -> Int:
    """`verify_c_call` of a method that takes no X, y or weights and no dst, for a caller that makes the same call many
    times and packed its named values once (`verify_c_packed`; usermodel/replay.mojo: a program replayed at every
    evaluation of a solver packed "condition" and "otherwise" again each time, and looked the entry's slot up by its
    name each time). The same entry, the same words; the caller keeps the values `packed` was made from alive and
    unchanged, and uses `packed` with this entry alone (its `entry` word is this entry's address). Once per call."""
    var n_arrays = len(datas)
    if (len(ranks) != n_arrays or len(shapes) != n_arrays or len(dtypes) != n_arrays
            or (len(array_keys) != 0 and len(array_keys) != n_arrays)):
        raise Error("RuntimeError: " + _WORDS + "a call's array block is not one word per array")
    if packed.entry == 0:
        packed.entry = _entry(VERIFY_C_CALL_NAMED)  # (published once a library a process and never moved)
    var noticed = False
    return _call_named(packed.entry, family, state, op, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, packed.named, array_keys,
                       datas, ranks, shapes, dtypes, 0, 0, 0, 0, flags, 0, noticed)


@always_inline
def _call_named(entry: Int, family: Int, state: Int, op: Int, x: Int, rows: Int, cols: Int, x_dtype: Int, y: Int,
                y_rows: Int, y_cols: Int, y_dtype: Int, weights: Int, weights_len: Int, weights_dtype: Int,
                named: _CNamed, array_keys: List[String], datas: List[Int], ranks: List[Int64], shapes: List[Int],
                dtypes: List[Int64], dst: Int, dst_rank: Int, dst_shape: Int, dst_dtype: Int, flags: Int,
                value_at: Int, mut noticed: Bool) raises -> Int:
    """mojolearn_member_call_named (its published address `entry`) with named values already in the C form: THE one
    body of `verify_c_call_noticed` (which packs them for its call) and `verify_c_call_packed` (whose caller packed
    them once), inlined into each: the statements that stood in `verify_c_call_noticed` after the packing (lane
    w1382)."""
    var n_arrays = len(datas)
    var akeys = _CKeys(array_keys)
    # [0 *result | 1 *value (a float64 word) | 2 dsts[0] | 3 dst_ranks[0] | 4 dst_shapes[0] | 5 dst_dtypes[0]]
    # (on this frame: audit w1374, lane w1351's T2. It was a list, one allocation a call, which a program replayed in a
    # solver's loop and every estimator node of a session made for six words)
    var out = Array[Int64, 6](fill=Int64(0))
    out[2] = Int64(dst)
    out[3] = Int64(dst_rank)
    out[4] = Int64(dst_shape)
    out[5] = Int64(dst_dtype)
    var at = Int(out.unsafe_ptr())
    var n_dst = 1 if dst != 0 else 0
    var rc = column_call36(entry, family, state, op, x, rows, cols, x_dtype, y, y_rows, y_cols,
                           y_dtype, weights, weights_len, weights_dtype, named.n, named.keys_at(), named.kinds_at(),
                           named.numbers_at(), named.integers_at(), named.texts_at(), named.tuples_at(),
                           named.handles_at(), n_arrays, akeys.keys_at(), _address_int(datas), _address_i64(ranks),
                           _address_int(shapes), _address_i64(dtypes), n_dst, at + 16 if n_dst > 0 else 0,
                           at + 24 if n_dst > 0 else 0, at + 32 if n_dst > 0 else 0, at + 40 if n_dst > 0 else 0,
                           flags, at + 8, at)
    _ = len(named.words)  # read through their addresses during the call (AGENTS.md part 6)
    _ = len(named.text_store)
    _ = len(named.keys.words)
    _ = len(akeys.words)
    _ = len(datas)
    _ = len(ranks)
    _ = len(shapes)
    _ = len(dtypes)
    var handle = Int(out[0])
    if value_at != 0:
        # the call's value word as the caller reads it (mojolearn_member_call_named's `value`: an admit method's scalar
        # output, Sequential.train_step's loss), copied for the caller's judging; one copy per call that asks for it
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=value_at)[] = out[1]
    _ = out  # written through its address above
    noticed = rc == VERIFY_C_NOTICED
    if rc != VERIFY_C_OK and rc != VERIFY_C_NOTICED:
        verify_c_result_free(handle)  # (a refused call answers no RESULT: 0, nothing freed)
        raise Error(verify_c_refusal())
    return handle


def verify_c_digest(family: Int, state: Int) raises -> String:
    """The fitted digest of C state `state` through mojolearn_member_digest (64 lowercase hex digits), as a caller
    reads it. Refused in the caller's words. Once per digested state."""
    var buf = List[UInt8](length=65, fill=UInt8(0))
    var length = List[Int64](length=1, fill=Int64(0))
    var rc = column_call5(_entry(VERIFY_C_DIGEST), family, state, Int(buf.unsafe_ptr()), len(buf),
                          Int(length.unsafe_ptr()))
    _check(rc)
    var n = Int(length[0])
    _ = len(length)  # written through its address above
    if n <= 0 or n >= len(buf):
        raise Error("RuntimeError: " + _WORDS + "mojolearn_member_digest answered a digest of " + String(n) + " bytes")
    var hex = _text_of(buf, n)
    _ = len(buf)  # written through its address above
    return hex^


def verify_c_result_digest(result: Int, name: String) raises -> String:
    """The digest of RESULT `result` under `name` ("<class>.<method>", a function's path) through
    mojolearn_result_digest (64 lowercase hex digits over its fields in name order), as a caller reads it. Refused in
    the caller's words. Once per digested RESULT."""
    var text = _c_text(name)
    var buf = List[UInt8](length=65, fill=UInt8(0))
    var length = List[Int64](length=1, fill=Int64(0))
    var rc = column_call5(_entry(VERIFY_C_RESULT_DIGEST), result, Int(text.unsafe_ptr()), Int(buf.unsafe_ptr()),
                          len(buf), Int(length.unsafe_ptr()))
    _ = len(text)  # read through its address during the call
    _check(rc)
    var n = Int(length[0])
    _ = len(length)  # written through its address above
    if n <= 0 or n >= len(buf):
        raise Error("RuntimeError: " + _WORDS + "mojolearn_result_digest answered a digest of " + String(n) + " bytes")
    var hex = _text_of(buf, n)
    _ = len(buf)  # written through its address above
    return hex^


def verify_c_free(family: Int, state: Int) raises:
    """Free C state `state` through mojolearn_member_free, as a caller frees it. Refused in the caller's words."""
    _check(column_call2(_entry(VERIFY_C_FREE), family, state))


def verify_c_grid(state: Int, which: Int, key: String, values: List[SchemaValue]) raises:
    """One param_grid / param_distributions entry of search state `state` through mojolearn_estimator_grid, as a caller
    gives it: dict `which`, key `key`, its candidate values as named values without names (positional: the entry names
    each by the key). Refused in the caller's words. Once per (dict, key) of a lane's grid."""
    var names = List[String](capacity=max(len(values), 1))
    for _ in range(len(values)):  # small-loop(the candidates of one grid entry)
        names.append(key.copy())
    var named = _c_named(names, values, True)
    var text = _c_text(key)
    var rc = column_call10(_entry(VERIFY_C_GRID), state, which, Int(text.unsafe_ptr()), named.n, named.kinds_at(),
                           named.numbers_at(), named.integers_at(), named.texts_at(), named.tuples_at(),
                           named.handles_at())
    _ = len(text)  # read through their addresses during the call
    _ = len(named.words)
    _ = len(named.text_store)
    _ = len(named.keys.words)
    _ = len(values)
    _check(rc)


def verify_c_folds(state: Int, folds: List[VerifySide]) raises:
    """The explicit folds of state `state`'s cv through mojolearn_estimator_folds, as a caller gives them: `folds` holds
    each fold's training rows, then its test rows. Refused in the caller's words. Once per make given folds."""
    for f in range(len(folds) // 2):  # small-loop(the folds of one cv)
        ref train = folds[2 * f].rows
        ref test = folds[2 * f + 1].rows
        _check(column_call6(_entry(VERIFY_C_FOLDS), state, f, Int(train.unsafe_ptr()), len(train),
                            Int(test.unsafe_ptr()), len(test)))


def verify_c_set_params(state: Int, keys: List[String], values: List[SchemaValue]) raises:
    """set_params of C state `state` through mojolearn_estimator_set_params, as a caller sets them: the named values
    (handles allowed). Refused in the caller's words (an unknown name, a refused value). Once per set_params."""
    var named = _c_named(keys, values, True)
    var rc = column_call9(_entry(VERIFY_C_SET_PARAMS), state, named.n, named.keys_at(), named.kinds_at(),
                          named.numbers_at(), named.integers_at(), named.texts_at(), named.tuples_at(),
                          named.handles_at())
    _ = len(named.words)  # read through their addresses during the call
    _ = len(named.text_store)
    _ = len(named.keys.words)
    _ = len(values)
    _check(rc)


def verify_c_saved_bytes(family: Int, state: Int, blob: Bool) raises -> List[UInt8]:
    """The saved bytes of C state `state` as a caller saves it, through the entry's two calls (buf NULL sizes the
    bytes and keeps them on the state; the second call copies them): its MODEL FILE (mojolearn_model_save: a fitted
    state), or with `blob` its STATE BLOB (mojolearn_state_save: every language's saved state). Refused in the caller's
    words (an unfitted state, a class with no model file). Once per saved state."""
    var entry = _entry(VERIFY_C_STATE_SAVE if blob else VERIFY_C_MODEL_SAVE)  # read once for both calls (lane w110a)
    var length = List[Int64](length=1, fill=Int64(0))
    _check(column_call5(entry, family, state, 0, 0, Int(length.unsafe_ptr())))
    var n = Int(length[0])
    if n <= 0:
        raise Error("RuntimeError: " + _WORDS + "the save answered " + String(n) + " bytes")
    var bytes = List[UInt8](length=n, fill=UInt8(0))
    _check(column_call5(entry, family, state, Int(bytes.unsafe_ptr()), n, Int(length.unsafe_ptr())))
    if Int(length[0]) != n:
        raise Error("RuntimeError: " + _WORDS + "the save answered " + String(Int(length[0]))
            + " bytes at its copy call, " + String(n) + " at its sizing call")
    _ = len(length)  # written through its address above
    return bytes^


def verify_c_loaded(bytes: List[UInt8], expected: String, blob: Bool, mut family: Int,
                    device: Int = VERIFY_C_DEVICE_DEFAULT) raises -> Int:
    """A state from saved `bytes` as a caller loads it, on `device` (MOJOLEARN_DEVICE_DEFAULT: this library's column): a MODEL
    FILE through mojolearn_model_load_as, or with `blob` a STATE BLOB through mojolearn_state_load; `expected` the
    class it must be ("": any). Its handle (free it with `verify_c_free`), the family the entry answered into
    `family`. A load takes the process lock (core/process_lock.mojo): it runs on the verify's own thread, never in a
    pool lane. Refused in the caller's words. Once per load."""
    var text = _c_text(expected)
    var out = List[Int64](length=2, fill=Int64(0))  # *family, *state
    var at = Int(out.unsafe_ptr())
    var rc = column_call6(_entry(VERIFY_C_STATE_LOAD if blob else VERIFY_C_MODEL_LOAD_AS),
                          Int(bytes.unsafe_ptr()) if len(bytes) > 0 else 0, len(bytes), device,
                          Int(text.unsafe_ptr()) if expected.byte_length() > 0 else 0, at, at + 8)
    _ = len(text)  # read through their addresses during the call
    _ = len(bytes)
    _check(rc)
    family = Int(out[0])
    var state = Int(out[1])
    _ = len(out)  # written through its address above
    if state == 0:
        raise Error("RuntimeError: " + _WORDS + "the load answered no state")
    return state


def verify_c_function_call(function: Int, keys: List[String], values: List[SchemaValue], array_keys: List[String],
                           datas: List[Int], ranks: List[Int64], shapes: List[Int], dtypes: List[Int64],
                           scalars: Int, n_scalars: Int) raises -> Int:
    """mojolearn_function_call of function `function` as a caller calls it: its values as named values (handles
    allowed: the states a lane made), its arrays as the block of `array_keys`, element addresses `datas`, ranks,
    extents addresses `shapes` and dtype words (each array read in place), no dsts (every output kept in the RESULT),
    `n_scalars` doubles at `scalars` for its visible scalar outputs, and a RESULT asked: its handle (free it with
    `verify_c_result_free`; 0 none). Refused in the caller's words. Once per call."""
    var n_arrays = len(datas)
    if len(array_keys) != n_arrays or len(ranks) != n_arrays or len(shapes) != n_arrays or len(dtypes) != n_arrays:
        raise Error("RuntimeError: " + _WORDS + "a function call's array block is not one word per array")
    var named = _c_named(keys, values, True)
    var akeys = _CKeys(array_keys)
    var result = List[Int64](length=1, fill=Int64(0))
    var rc = column_call23(_entry(VERIFY_C_FUNCTION_CALL), function, named.n, named.keys_at(), named.kinds_at(),
                           named.numbers_at(), named.integers_at(), named.texts_at(), named.tuples_at(),
                           named.handles_at(), n_arrays, akeys.keys_at(), _address_int(datas), _address_i64(ranks),
                           _address_int(shapes), _address_i64(dtypes), 0, 0, 0, 0, 0, scalars, n_scalars,
                           Int(result.unsafe_ptr()))
    _ = len(named.words)  # read through their addresses during the call
    _ = len(named.text_store)
    _ = len(named.keys.words)
    _ = len(akeys.words)
    _ = len(values)
    _ = len(datas)
    _ = len(ranks)
    _ = len(shapes)
    _ = len(dtypes)
    var handle = Int(result[0])
    _ = len(result)  # written through its address above
    if rc != VERIFY_C_OK and rc != VERIFY_C_NOTICED:
        verify_c_result_free(handle)  # (a refused call answers no RESULT: 0, nothing freed)
        raise Error(verify_c_refusal())
    return handle


def verify_c_function_call_kept(function: Int, mut packed: VerifyCPacked, keep: Bool, array_keys: List[String],
                                datas: List[Int], ranks: List[Int64], shapes: List[Int], dtypes: List[Int64],
                                scalars: Int, n_scalars: Int) raises -> Int:
    """THE CALL OF A SESSION'S FUNCTION NODE (lane w1382; autograd/function_node.mojo `fn_call`): function `function`
    called through the C root's inside entry (VERIFY_C_FUNCTION_CALL_KEPT: mojolearn_function_call's own body, no dsts)
    with its named values as `packed` holds them, its arrays as `verify_c_function_call` takes them, `n_scalars`
    doubles at `scalars`, and a RESULT asked: its handle (free it with `verify_c_result_free`; 0 none).
    `keep`: the caller makes this call again with the same `packed` (values that do not change): the root then keeps
    its decoded copy of the values under `packed.kept` after the first call that ran, and the later calls read no key
    and decode no value; `packed` is used with this entry alone. Not `keep` (values packed for this call): the root
    decodes them, as mojolearn_function_call does. Refused in the caller's words. Once per call: no packing, and no
    slot read after the first call of one `packed`."""
    var n_arrays = len(datas)
    if len(array_keys) != n_arrays or len(ranks) != n_arrays or len(shapes) != n_arrays or len(dtypes) != n_arrays:
        raise Error("RuntimeError: " + _WORDS + "a function call's array block is not one word per array")
    if packed.entry == 0:
        packed.entry = _entry(VERIFY_C_FUNCTION_CALL_KEPT)  # (published once a library a process and never moved)
    var entry = packed.entry
    var akeys = _CKeys(array_keys)
    # [0 *result | 1 the root's word of the kept values, read and written by the entry]
    var words = Array[Int64, 2](fill=Int64(0))
    words[1] = Int64(packed.kept)
    var at = Int(words.unsafe_ptr())
    var rc = column_call23(entry, function, packed.named.n, packed.named.keys_at(), packed.named.kinds_at(),
                           packed.named.numbers_at(), packed.named.integers_at(), packed.named.texts_at(),
                           packed.named.tuples_at(), packed.named.handles_at(), n_arrays, akeys.keys_at(),
                           _address_int(datas), _address_i64(ranks), _address_int(shapes), _address_i64(dtypes),
                           at + 8 if keep else 0, 0, 0, 0, 0, scalars, n_scalars, at)
    _ = len(packed.named.words)  # read through their addresses during the call (AGENTS.md part 6)
    _ = len(packed.named.text_store)
    _ = len(packed.named.word_store)
    _ = len(packed.named.keys.words)
    _ = len(akeys.words)
    _ = len(datas)
    _ = len(ranks)
    _ = len(shapes)
    _ = len(dtypes)
    var handle = Int(words[0])
    if keep:
        packed.kept = Int(words[1])  # (a refused call leaves the word as it was: 0 at a first call)
    _ = words  # written through its address above
    if rc != VERIFY_C_OK and rc != VERIFY_C_NOTICED:
        verify_c_result_free(handle)  # (a refused call answers no RESULT: 0, nothing freed)
        raise Error(verify_c_refusal())
    return handle


def verify_c_result_free(result: Int):
    """Free RESULT `result` through mojolearn_result_free (the folds states it owns with it), as a caller frees it; 0:
    nothing. Never raises (a release path: an unpublished table leaves the RESULT to the process)."""
    if result == 0:
        return
    try:
        _ = _call1(_entry(VERIFY_C_RESULT_FREE), result)
    except:
        pass


def verify_c_result_dlpack(result: Int, name: String) raises -> Int:
    """RESULT field `name` as the DLManagedTensor mojolearn_result_dlpack hands out over the field's own memory: its
    address, which the caller gives back once with `verify_c_dlpack_free`. Refused in the caller's words. Once per
    device output a lane reads (lane w1043)."""
    var text = _c_text(name)
    var managed = List[Int64](length=1, fill=Int64(0))
    var rc = column_call4(_entry(VERIFY_C_RESULT_DLPACK), result, Int(text.unsafe_ptr()), 0, Int(managed.unsafe_ptr()))
    _ = len(text)  # read through its address during the call
    var tensor = Int(managed[0])
    _ = len(managed)  # written through its address above
    _check(rc)
    return tensor


def verify_c_dlpack_free(tensor: Int) raises:
    """The deleter of `tensor` called through mojolearn_dlpack_free, as a language that cannot call a C function pointer
    does (lane w1043)."""
    _check(column_call2(_entry(VERIFY_C_DLPACK_FREE), tensor, 0))


# ---- a lane's reads of a state: get_params and a TEXT attribute


def verify_c_param_names(state: Int) raises -> String:
    """scikit-learn's get_params(deep=False) keys of C state `state` through mojolearn_estimator_param_names, as a
    caller reads them: "<count>" then each key on its own line. Refused in the caller's words. Once per such read."""
    var words = List[Int64](length=2, fill=Int64(0))  # *length, *count
    var at = Int(words.unsafe_ptr())
    var entry = _entry(VERIFY_C_PARAM_NAMES)  # read once for both calls (lane w110a)
    _check(column_call6(entry, state, 0, 0, 0, at, at + 8))
    var n = Int(words[0])
    var buf = List[UInt8](length=n + 1, fill=UInt8(0))
    _check(column_call6(entry, state, 0, Int(buf.unsafe_ptr()), len(buf), at, at + 8))
    var count = Int(words[1])
    _ = len(words)  # written through its address above
    var joined = _text_of(buf, n)
    _ = len(buf)  # written through its address above
    return String(count) + "\n" + joined.replace(chr(0), "\n")


def verify_c_param_text(state: Int, key: String) raises -> String:
    """scikit-learn's get_params()[key] of C state `state` as a caller reads it (mojolearn_estimator_get_param, then
    mojolearn_estimator_get_param_sizes and mojolearn_estimator_get_param_items for its elements), written as one
    text a lane hashes: "<kind>:<integer>:<number's word>:<text>", then each element's float64 word after ",", each
    exact integer after ";" and the joined names after "#". A STATE's handle differs per run, so of an ESTIMATOR value
    only its kind is written, of an ESTIMATOR_LIST its count and names, and of a nested value (a TREE, whose nodes may
    name states) its kind and node count. Refused in the caller's words (an unknown key). Once per named read."""
    var name = _c_text(key)
    var name_at = Int(name.unsafe_ptr())
    # [0 kind | 1 number's word | 2 integer | 3 text length | 4 n_numbers | 5 n_integers | 6 texts length | 7 count |
    #  8 texts length again]
    var words = List[Int64](length=9, fill=Int64(0))
    var at = Int(words.unsafe_ptr())
    var get_param = _entry(VERIFY_C_GET_PARAM)  # read once for both calls (lane w110a)
    _check(column_call9(get_param, state, name_at, at, at + 8, at + 16, 0, 0, at + 24, 0))
    var kind = Int(words[0])
    var text_length = Int(words[3])
    var text = List[UInt8](length=text_length + 1, fill=UInt8(0))
    if text_length > 0:
        _check(column_call9(get_param, state, name_at, 0, 0, 0, Int(text.unsafe_ptr()), len(text), 0, 0))
    var written = String(kind)
    if kind == SCHEMA_VALUE_ESTIMATOR:
        _ = len(name)
        _ = len(words)
        return written^
    written += ":" + String(words[2]) + ":" + String(words[1]) + ":" + _text_of(text, text_length)
    _ = len(text)  # written through its address above
    if kind == VERIFY_C_VALUE_TREE:
        _ = len(name)
        _ = len(words)
        return written^
    _check(column_call5(_entry(VERIFY_C_GET_PARAM_SIZES), state, name_at, at + 32, at + 40, at + 48))
    var n_numbers = Int(words[4])
    var n_integers = Int(words[5])
    var texts_length = Int(words[6])
    var numbers = List[Int64](length=max(n_numbers, 1), fill=Int64(0))  # float64 words, read as their bits
    var integers = List[Int64](length=max(n_integers, 1), fill=Int64(0))
    var texts = List[UInt8](length=texts_length + 1, fill=UInt8(0))
    _check(column_call11(_entry(VERIFY_C_GET_PARAM_ITEMS), state, name_at, 0,  # (flags 0: a matrix row-major)
                         Int(numbers.unsafe_ptr()) if n_numbers > 0 else 0, n_numbers,
                         Int(integers.unsafe_ptr()) if n_integers > 0 else 0, n_integers,
                         Int(texts.unsafe_ptr()) if texts_length > 0 else 0, len(texts) if texts_length > 0 else 0,
                         at + 56, at + 64))
    _ = len(name)  # read through its address during the calls
    _ = len(words)  # written through its address above
    for j in range(n_numbers):  # small-loop(the value's elements: a few)
        written += "," + String(numbers[j])
    if kind != SCHEMA_VALUE_ESTIMATOR_LIST:
        for j in range(n_integers):  # small-loop(the value's exact integers: a few)
            written += ";" + String(integers[j])
    else:
        written += ";" + String(n_integers)  # the list's count, never its handles
    if texts_length > 0:
        written += "#" + _text_of(texts, texts_length)
    _ = len(numbers)  # written through their addresses above
    _ = len(integers)
    _ = len(texts)
    return written^


def verify_c_attribute_shape(class_name: String, state: Int, attribute: String) raises -> List[Int]:
    """THE RUN-TIME SHAPE of fitted attribute `attribute` of C state `state` (a state of class `class_name`) through
    mojolearn_estimator_attribute_shape_n, as a caller reads it: [rank, extent 0, ..., extent rank - 1]. What it
    reads (core/member_schema_run.mojo `schema_attribute_shape` -> `schema_attribute_read`): the member's EXPORT of the
    attribute's block, a view of the words the fitted state holds (the same export the digest's attribute walk made
    just before, core/member_digest.mojo `_attributes`), under the one-state lock rule every entry of a lane's state
    takes; an element copy only for an attribute the schema converts (`_converted`: negated, as I64 / bool), a TEXT or
    labels read (a few bytes), never a device download the digest's walk did not already make (a member keeps the
    words it downloaded: decomposition/xdecomp_member.mojo `_mani_download`, training/optim_member.mojo
    `_download_moments` when stale). Refused in the caller's words (an attribute this state does not hold). Once per
    attribute a fit-only lane judges."""
    var cls = _c_text(class_name)
    var name = _c_text(attribute)
    var rank = List[Int64](length=1, fill=Int64(0))
    var extents = List[Int64](length=8, fill=Int64(0))  # MOJOLEARN_SHAPE_MAX: every attribute's rank
    var rc = column_call6(_entry(VERIFY_C_ATTRIBUTE_SHAPE), Int(cls.unsafe_ptr()), state, Int(name.unsafe_ptr()),
                          Int(rank.unsafe_ptr()), Int(extents.unsafe_ptr()), 8)
    _ = len(cls)  # read through their addresses during the call
    _ = len(name)
    _check(rc)
    var r = Int(rank[0])
    var out = List[Int](capacity=1 + max(min(r, 8), 0))
    out.append(r)
    for a in range(min(r, 8)):  # small-loop(the attribute's axes: at most 8)
        out.append(Int(extents[a]))
    _ = len(rank)  # written through their addresses above
    _ = len(extents)
    return out^


def verify_c_attribute_values(class_name: String, state: Int, attribute: String, mut data: List[UInt8]) raises -> Int:
    """THE ELEMENTS of numeric fitted attribute `attribute` of C state `state` (a state of class `class_name`) through
    mojolearn_estimator_attribute's two calls, as a caller reads it (sized, then copied as stored, dense row-major):
    `data` receives its bytes; returns its dtype word (MOJOLEARN_DTYPE_F32 / _F64 / _I32 / _I64: the MEMBER_* codes of
    the same numbers). Any other dtype (a TEXT, a flag, a list) is refused in words: a lane states values only of a
    numeric array. Refused in the caller's words otherwise (an attribute the state does not hold). Audit w530-t16a:
    read once per attribute whose values a fit-only lane states (core/verify_run.mojo `_attributes_judge`), after the
    fit and its digest; the export is the view the digest's walk already read, so the one copy here is the read."""
    var cls = _c_text(class_name)
    var name = _c_text(attribute)
    var words = List[Int64](length=3, fill=Int64(0))  # *rows, *cols, *dtype
    var at = Int(words.unsafe_ptr())
    var entry = _entry(VERIFY_C_ATTRIBUTE)  # read once for both calls
    _check(column_call9(entry, Int(cls.unsafe_ptr()), state, Int(name.unsafe_ptr()), 0, 0, -1, at, at + 8, at + 16))
    var count = Int(words[0]) * Int(words[1])
    var dtype = Int(words[2])
    var width = 4 if dtype == 0 or dtype == 2 else (8 if dtype == 1 or dtype == 3 else 0)
    if width == 0 or count < 0:
        raise Error("RuntimeError: " + _WORDS + class_name + "." + attribute + " is no numeric array whose values a lane "
            + "can state (dtype " + String(dtype) + ")")
    data = List[UInt8](length=max(count * width, 1), fill=UInt8(0))
    if count > 0:
        _check(column_call9(entry, Int(cls.unsafe_ptr()), state, Int(name.unsafe_ptr()), Int(data.unsafe_ptr()),
                            count * width, -1, at, at + 8, at + 16))
    if count == 0:
        data = List[UInt8]()
    _ = len(cls)  # read through their addresses during the calls
    _ = len(name)
    _ = len(words)  # written through its address above
    return dtype


def verify_c_attribute_text(class_name: String, state: Int, attribute: String) raises -> String:
    """TEXT attribute `attribute` of C state `state` (a state of class `class_name`) through
    mojolearn_estimator_attribute's two calls, as a caller reads it: its first value (the bytes up to the first NUL).
    An attribute that is no TEXT, or holds none, is refused in words. Refused in the caller's words otherwise. Once
    per attribute a lane's value names."""
    var cls = _c_text(class_name)
    var name = _c_text(attribute)
    var words = List[Int64](length=3, fill=Int64(0))  # *rows, *cols (a TEXT's byte count), *dtype
    var at = Int(words.unsafe_ptr())
    var entry = _entry(VERIFY_C_ATTRIBUTE)  # read once for both calls (lane w110a)
    _check(column_call9(entry, Int(cls.unsafe_ptr()), state, Int(name.unsafe_ptr()), 0, 0, -1, at, at + 8, at + 16))
    var n = Int(words[1])
    if Int(words[2]) != VERIFY_C_DTYPE_TEXT or n <= 0:
        raise Error("RuntimeError: " + _WORDS + class_name + "." + attribute + " is no TEXT attribute a lane value "
            + "can name (dtype " + String(Int(words[2])) + ", " + String(n) + " bytes)")
    var bytes = List[UInt8](length=n + 1, fill=UInt8(0))
    _check(column_call9(entry, Int(cls.unsafe_ptr()), state, Int(name.unsafe_ptr()), Int(bytes.unsafe_ptr()), n, -1,
                        at, at + 8, at + 16))
    _ = len(cls)  # read through their addresses during the calls
    _ = len(name)
    _ = len(words)  # written through its address above
    var kept = List[UInt8](capacity=max(n, 1))
    for i in range(n):  # small-loop(one attribute text's bytes, once per marked value)
        if bytes[i] == 0:
            break
        kept.append(bytes[i])
    _ = len(bytes)  # written through its address above
    return String(StringSlice(unsafe_from_utf8=Span(kept)))


# ---- an attribute as presented (lane w520-s3a)


def verify_c_present(state: Int, name: String) raises -> Int:
    """Fitted attribute `name` of C state `state` through mojolearn_estimator_present, as a caller reads it: the handle
    of the RESULT holding its presented value (one field named `name`, or a list's items under it). The caller frees
    it (`verify_c_result_free`). Refused in the caller's words. Once per read."""
    var text = _c_text(name)
    var out = List[Int64](length=1, fill=Int64(0))
    var rc = column_call3(_entry(VERIFY_C_PRESENT), state, Int(text.unsafe_ptr()), Int(out.unsafe_ptr()))
    _ = len(text)  # read through its address during the call (AGENTS.md part 6)
    var handle = Int(out[0])
    _ = len(out)  # written through its address above
    if rc != VERIFY_C_OK and rc != VERIFY_C_NOTICED:
        verify_c_result_free(handle)
        raise Error(verify_c_refusal())
    return handle


# ---- a fitted state's warnings (lane w708a)


def verify_c_notices(family: Int, state: Int, mut texts: List[String], mut categories: List[Int]) raises:
    """The warnings C state `state`'s last fit left, through mojolearn_estimator_notice as a caller reads them (the
    count, then each text's length, then its bytes and category), appended to `texts` and `categories`
    (MOJOLEARN_NOTICE_CATEGORY_*). Refused in the caller's words. Once per fit whose form reports them; one call when
    there is none."""
    var words = List[Int64](length=3, fill=Int64(0))  # *length, *category, *count
    var at = Int(words.unsafe_ptr())
    var entry = _entry(VERIFY_C_NOTICE)
    _check(column_call8(entry, family, state, -1, 0, 0, 0, 0, at + 16))
    var count = Int(words[2])
    for i in range(count):  # small-loop(one fit's warnings: a handful)
        _check(column_call8(entry, family, state, i, 0, 0, at, 0, 0))
        var n = Int(words[0])
        var bytes = List[UInt8](length=n + 1, fill=UInt8(0))
        _check(column_call8(entry, family, state, i, Int(bytes.unsafe_ptr()), n + 1, at, at + 8, 0))
        texts.append(_text_of(bytes, n))
        categories.append(Int(words[1]))
        _ = len(bytes)  # written through its address above
    _ = len(words)  # written through its address above


# ---- a function's id by its path (lane w657, task L9)


def verify_c_function_find(name: String) raises -> Int:
    """The id of the public function `name` ("neighbors_graph": a top-level function's bare name) through
    mojolearn_function_find, as a caller finds it (the FRONT's table: a unit compiles none). Refused in the caller's
    words (no such function). Once per name per call that needs it (formats/single_cell_exec.mojo: one per workflow
    step that runs a function)."""
    var text = _c_text(name)
    var out = List[Int64](length=1, fill=Int64(0))
    var rc = column_call2(_entry(VERIFY_C_FUNCTION_FIND), Int(text.unsafe_ptr()), Int(out.unsafe_ptr()))
    _ = len(text)  # read through its address during the call (AGENTS.md part 6)
    var id = Int(out[0])
    _ = len(out)  # written through its address above
    _check(rc)
    return id


# ---- what a function answers and where this library runs it (lane w877: a Session's function node)


#: the bytes of one output name's buffer (the names are a few letters; a longer one is refused by the entry in words)
comptime _OUTPUT_NAME_BYTES = 256


def verify_c_function_describe(function: Int, mut devices: Int) raises -> Int:
    """The number of VISIBLE outputs of function `function`, and into `devices` the devices this library runs it on
    (the MOJOLEARN_DEVICE_* bits mojolearn_member_capabilities answers: bit 0 the GPU, bit 1 the CPU; 0: this library
    does not run it), through mojolearn_function_describe as a caller reads them. Refused in the caller's words. Once
    per function per session (autograd/function_node.mojo keeps the answer)."""
    var words = List[Int64](length=2, fill=Int64(0))  # *n_outputs, *devices
    var at = Int(words.unsafe_ptr())
    var rc = column_call7(_entry(VERIFY_C_FUNCTION_DESCRIBE), function, 0, 0, at, at + 8, 0, 0)
    var count = Int(words[0])
    devices = Int(words[1])
    _ = len(words)  # written through its address above
    _check(rc)
    return count


def verify_c_function_output(function: Int, index: Int, mut kind: Int) raises -> String:
    """The name of VISIBLE output `index` of function `function`, and into `kind` its MOJOLEARN_OUTPUT_KIND_* word (0 a
    scalar value, 1 an array, 2 a data-sized array, 3 a state), through mojolearn_function_output as a caller reads
    them. Refused in the caller's words (an index past the last output). Once per output per function per session."""
    var name = List[UInt8](length=_OUTPUT_NAME_BYTES, fill=UInt8(0))
    var words = List[Int64](length=2, fill=Int64(0))  # *length, *kind
    var at = Int(words.unsafe_ptr())
    var rc = column_call8(_entry(VERIFY_C_FUNCTION_OUTPUT), function, index, Int(name.unsafe_ptr()), _OUTPUT_NAME_BYTES,
                          at, at + 8, 0, 0)
    var n = Int(words[0])
    kind = Int(words[1])
    _ = len(words)  # written through its address above
    _check(rc)
    var text = _text_of(name, n)
    _ = len(name)  # written through its address above
    return text^


#: the bytes a signature is first read with: the longest of the library's is shorter; a longer one is read again whole
comptime _SIGNATURE_BYTES = 2048


def verify_c_function_signature(function: Int) raises -> String:
    """The signature of function `function` as its reference writes it (core/function_call.mojo FunctionLayout.signature;
    autograd/function_bind.mojo reads it). Once per function per session."""
    var buf = List[UInt8](length=_SIGNATURE_BYTES, fill=UInt8(0))
    var word = List[Int64](length=1, fill=Int64(0))
    var entry = _entry(VERIFY_C_FUNCTION_SIGNATURE)
    var rc = column_call5(entry, function, Int(buf.unsafe_ptr()), len(buf), Int(word.unsafe_ptr()), 0)
    var n = Int(word[0])
    if rc == VERIFY_C_OK and n >= len(buf):
        buf = List[UInt8](length=n + 1, fill=UInt8(0))
        rc = column_call5(entry, function, Int(buf.unsafe_ptr()), len(buf), Int(word.unsafe_ptr()), 0)
    _ = len(word)  # written through its address above
    _check(rc)
    var text = _text_of(buf, n)
    _ = len(buf)  # written through its address above
    return text^


def verify_c_member_signature(path: String, mut text: String) raises -> Int:
    """What `path` names (autograd/function_bind.mojo PATH_*): 0 no class of the library's, 1 a class, 2 a member of one,
    and into `text` the arguments it takes by position (tools/ops/gen_member_schema.py `member_signature_text`). A member the
    class has not is refused in Python's words. Once per path per session."""
    var name = _c_text(path)
    var buf = List[UInt8](length=_SIGNATURE_BYTES, fill=UInt8(0))
    var words = List[Int64](length=2, fill=Int64(0))
    var entry = _entry(VERIFY_C_MEMBER_SIGNATURE)
    var at = Int(words.unsafe_ptr())
    var rc = column_call5(entry, Int(name.unsafe_ptr()), Int(buf.unsafe_ptr()), len(buf), at, at + 8)
    var n = Int(words[0])
    if rc == VERIFY_C_OK and n >= len(buf):
        buf = List[UInt8](length=n + 1, fill=UInt8(0))
        rc = column_call5(entry, Int(name.unsafe_ptr()), Int(buf.unsafe_ptr()), len(buf), at, at + 8)
    _ = len(name)  # read through its address above
    var kind = Int(words[1])
    _ = len(words)  # written through its address above
    _check(rc)
    text = _text_of(buf, n)
    _ = len(buf)  # written through its address above
    return kind


# ---- what a method is and answers, a parameter's number, and where a state runs (lane w887: a Session's estimator node)


def verify_c_method(estimator: String, method: String) raises -> List[Int]:
    """Method `method` of class `estimator` through mojolearn_estimator_method, as a caller reads it: [op, fit_output,
    inputs, output, output_dtype, role, query, new states] (MOJOLEARN_OP_* / _INPUT_* / _OUTPUT_* / _ROLE_*; query -1:
    none; new states: bit k when output k is a state the call makes). Refused in the caller's words (Python's
    AttributeError for an unknown one). Once per node per session."""
    var cls = _c_text(estimator)
    var name = _c_text(method)
    var words = List[Int64](length=8, fill=Int64(0))
    var at = Int(words.unsafe_ptr())
    var rc = column_call13(_entry(VERIFY_C_ESTIMATOR_METHOD), Int(cls.unsafe_ptr()), Int(name.unsafe_ptr()), 0, 0, 0,
                           at + 56, at, at + 8, at + 16, at + 24, at + 32, at + 40, at + 48)
    _ = len(cls)  # read through their addresses during the call (AGENTS.md part 6)
    _ = len(name)
    _check(rc)
    var out = List[Int](capacity=8)
    for k in range(8):  # small-loop(the method's eight words)
        out.append(Int(words[k]))
    return out^


def verify_c_method_output(estimator: String, method: String, index: Int, mut count: Int, mut rank: Int) raises -> String:
    """The name of output `index` of method `method` of class `estimator` through mojolearn_estimator_method_output, as
    a caller reads it; into `count` how many the method has, into `rank` 0 for a number, 1 or 2 for an array, -1 for the
    estimator itself (another negative word: the member decides). Refused in the caller's words. Once per output per
    node per session."""
    var cls = _c_text(estimator)
    var text = _c_text(method)
    var name = List[UInt8](length=_OUTPUT_NAME_BYTES, fill=UInt8(0))
    var words = List[Int64](length=3, fill=Int64(0))  # *n_outputs, *dtype, *rank
    var at = Int(words.unsafe_ptr())
    var rc = column_call8(_entry(VERIFY_C_METHOD_OUTPUT), Int(cls.unsafe_ptr()), Int(text.unsafe_ptr()), index,
                          Int(name.unsafe_ptr()), _OUTPUT_NAME_BYTES, at, at + 8, at + 16)
    _ = len(cls)  # read through their addresses during the call
    _ = len(text)
    count = Int(words[0])
    rank = Int(words[2])
    _ = len(words)  # written through its address above
    _check(rc)
    var n = 0
    while n < len(name) and name[n] != UInt8(0):  # small-loop(one output name's bytes)
        n += 1
    return _text_of(name, n)


def verify_c_state_on_gpu(family: Int, state: Int) raises -> Bool:
    """Whether C state `state` runs on the GPU, through mojolearn_member_used, as a caller reads it (a state made with
    device='cpu' on a GPU library runs on the CPU library beside it). Once per state made."""
    var device = List[Int64](length=1, fill=Int64(0))
    var rc = column_call5(_entry(VERIFY_C_MEMBER_USED), family, state, Int(device.unsafe_ptr()), 0, 0)
    var on = Int(device[0]) != VERIFY_C_DEVICE_CPU
    _ = len(device)  # written through its address above
    _check(rc)
    return on


def verify_c_state_class(state: Int) raises -> String:
    """The class name of C state `state` through mojolearn_estimator_class, as a caller reads it (the length, then the
    text). Once per state another state answered."""
    var length = List[Int64](length=1, fill=Int64(0))
    var entry = _entry(VERIFY_C_STATE_CLASS)
    _check(column_call5(entry, state, 0, 0, Int(length.unsafe_ptr()), 0))
    var n = Int(length[0])
    _ = len(length)  # written through its address above
    var text = List[UInt8](length=n + 1, fill=UInt8(0))
    _check(column_call5(entry, state, Int(text.unsafe_ptr()), n + 1, 0, 0))
    return _text_of(text, n)


def verify_c_member_reads(family: Int, state: Int, op: Int, query: Int) raises -> Int:
    """What C state `state` reads where it lies on the device: 1 the float32 rows of its operation `op` (`query` its family
    query, -1 none), 2 a fit's y beside them, 4 the parts of a fit's sparse keyword array (lane w1090), 0 nothing
    (the C root's `_member_reads_inside`). Once per such array of an estimator node's call, a device session's tensor."""
    var word = List[Int64](length=1, fill=Int64(0))
    var rc = column_call5(_entry(VERIFY_C_MEMBER_READS), family, state, op, query, Int(word.unsafe_ptr()))
    var reads = Int(word[0])
    _ = len(word)  # written through its address above
    _check(rc)
    return reads


def verify_c_param_items(state: Int, key: String, mut numbers: List[Float64], mut integers: List[Int64]) raises:
    """The elements of get_params()[key] of C state `state`, a value of several, through mojolearn_estimator_get_param_sizes and
    _get_param_items: its float64 `numbers` and its exact `integers` (of a list of estimators its columns' words and its handles, with
    SCHEMA_HANDLE_DROP and SCHEMA_HANDLE_PASSTHROUGH). Refused in the caller's words. Once per read."""
    var name = _c_text(key)
    var name_at = Int(name.unsafe_ptr())
    # [0 n_numbers | 1 n_integers | 2 texts length | 3 count | 4 texts length again]
    var sizes = List[Int64](length=5, fill=Int64(0))
    var at = Int(sizes.unsafe_ptr())
    _check(column_call5(_entry(VERIFY_C_GET_PARAM_SIZES), state, name_at, at, at + 8, at + 16))
    numbers = List[Float64](length=Int(sizes[0]), fill=0.0)
    integers = List[Int64](length=Int(sizes[1]), fill=Int64(0))
    _check(column_call11(_entry(VERIFY_C_GET_PARAM_ITEMS), state, name_at, 0,
                         Int(numbers.unsafe_ptr()) if len(numbers) > 0 else 0, len(numbers),
                         Int(integers.unsafe_ptr()) if len(integers) > 0 else 0, len(integers), 0, 0, at + 24, at + 32))
    _ = len(numbers)  # written through their addresses above
    _ = len(integers)
    _ = len(sizes)
    _ = len(name)


def verify_c_param_value(state: Int, key: String) raises -> SchemaValue:
    """get_params()[key] of C state `state` through mojolearn_estimator_get_param (and, for a tuple of numbers,
    mojolearn_estimator_get_param_sizes and _get_param_items), as a caller reads it: a None, a bool, a number, a text or
    a tuple of numbers. A value of another kind (an estimator, a dict) answers its kind alone, with no element. Refused
    in the caller's words. Once per parameter a derivative rule reads, per state."""
    var name = _c_text(key)
    var words = List[Int64](length=4, fill=Int64(0))  # *kind, *number (float64), *integer, *text_length
    var at = Int(words.unsafe_ptr())
    var entry = _entry(VERIFY_C_GET_PARAM)
    var name_at = Int(name.unsafe_ptr())
    _check(column_call9(entry, state, name_at, at, at + 8, at + 16, 0, 0, at + 24, 0))
    var kind = Int(words[0])
    if kind == SCHEMA_VALUE_TEXT:
        var n = Int(words[3])
        var text = List[UInt8](length=n + 1, fill=UInt8(0))
        _check(column_call9(entry, state, name_at, 0, 0, 0, Int(text.unsafe_ptr()), n + 1, 0, 0))
        var kept = _text_of(text, n)
        _ = len(text)  # written through their addresses above
        _ = len(words)
        _ = len(name)
        return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, kept^)
    if kind == SCHEMA_VALUE_NUMBERS or kind == SCHEMA_VALUE_ARRAY or kind == VERIFY_C_VALUE_INTEGERS:
        var items = List[Float64]()
        var whole = List[Int64]()
        verify_c_param_items(state, key, items, whole)
        if len(items) == 0:
            for j in range(len(whole)):  # small-loop(a tuple's numbers: a few)
                items.append(Float64(whole[j]))
        _ = len(words)
        _ = len(name)
        return SchemaValue(items^)
    var number = bitcast[DType.float64](words[1])
    var integer = words[2]
    _ = len(words)
    _ = len(name)
    if kind == SCHEMA_VALUE_INT:
        return SchemaValue(kind, number, integer, String(""))
    return SchemaValue(kind, number, String(""))


def verify_c_function_reads(function: Int, array: String) raises -> Int:
    """The dtypes in which function `function` reads its array argument `array` in device memory, one bit 1 << MEMBER
    dtype code each (core/function_call.mojo `function_device_read`); 0: on the host. Once per array argument of a
    device Session's function node per session (autograd/function_lend.mojo)."""
    var name = _c_text(array)
    var word = List[Int64](length=1, fill=Int64(0))
    var rc = column_call3(_entry(VERIFY_C_FUNCTION_READS), function, Int(name.unsafe_ptr()), Int(word.unsafe_ptr()))
    _ = len(name)  # read through its address during the call
    var codes = Int(word[0])
    _ = len(word)  # written through its address above
    _check(rc)
    return codes


# (Deleted, lane w691: `verify_c_dlpack_describe`, the wrapper of mojolearn_dlpack_describe, which left the header: a
# function lane's DLPack array goes to `verify_c_function_call` in the direct form, VERIFY_C_LAYOUT_DLPACK.)
