# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NATIVE RUN OF A PUBLIC FUNCTION'S x_prep PROGRAM (lane P3-F2a FN-STATS, 2026-12-06; docs/plans/
C_LIBRARY_PASS3_SPEC.md 4.4 "a RUN the door sequences"). Python-free (tools/python_free_dirs.sh): the C library's
typed function entries (x_prep/stats_entry.mojo, x_prep/prep_fn_entry.mojo) build the doors' own programs (the
builders of x_prep/stats_tests_run.mojo, x_prep/prep_rankdata_run.mojo, x_prep/prep_markers_run.mojo) and run them
here, where the Python doors run them through their `EncProg` (bindings/prep_encode_native_door.mojo `run_caps`).

ONE BODY. The run is the prep member's typed transport call, `_execute_at` (x_prep/prep_x_record.mojo: the same
`xprep_execute` and `xprep_release` the door's `xprep_run_records` makes), over THIS LIBRARY'S x_prep route: the
Select member's route row on this column (core/member_route_rows_fam2f.mojo `fam2f_route`: the column's x_prep
transport in `route.second`, its PREP_ROUTE_* words in `route.flags`, the words the Python door derives from the
image it selected, `prep_route_flags`). Each input record is the door's rule for a caller buffer
(bindings/x_prep_native_owner_door.mojo `xprep_run_records`, as x_prep/iterimp_native_runner.mojo `run` states it
line for line): an owner's buffer is put on the device directly when the run has the range runner and the put, it
holds `_PUT_WORDS` words or more and no stage rewrites it, else copied into the arena; the program's own words are
copied into the arena. A function call has no resident scope (the C library's functions take none), so no record is
resident: the door's run without a scope does the same.

The arena is the door's storage: the program's host words, and its scratch unless the route keeps scratch on the
device (`_enc_arena_words`), zeroed (`HostZeroArena`, fresh pages); the output region, when the program has one, its
own zeroed words. Both are owned by the `FnProgRun` the caller reads after the run.

CARE: once per call: the route (a few word writes, compile-time constants, `fam2f_route`), one record per program
input (a handful), the arena (the door's own), ONE transport run. Nothing per element here. State: none (a second
binary compiling this file holds no copy of anything).
"""
from x_prep.prep_encode_prog_run import EncProgram
from x_prep.x_prep_native_owner_run import XprepRunInput
from x_prep.prep_x_record import (
    _execute_at, _enc_arena_words, _PUT_WORDS, PREP_ROUTE_OUT, PREP_ROUTE_SCRATCH, PREP_ROUTE_RANGES,
    PREP_ROUTE_DEV_PUT,
)
from x_prep.host_zero_arena import HostZeroArena
from core.device_route import DeviceRoute
from core.fold_x_word import fold_x_slot, fold_x_word
from core.abi.abi_core import MemberCall, MemberPlan
from core.member_families import MEMBER_FAMILY_SELECT
from core.member_route_rule import MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from metricsfn.member_route_rows_fam2f import fam2f_route


def fn_select_plan() raises -> MemberPlan:
    """This library's Select member plan (family 36: its member entry and its x_prep route on this column), the
    route a Python image's `prep_function_route` derives for the public score functions on the same column. Once per
    call (a few word writes)."""
    return fam2f_route(MEMBER_FAMILY_SELECT, MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR)


struct FnProgRun(Movable):
    """One run's storage: `arena` the program's host words (and its host scratch), `store` its output region (empty
    when the program has none). The caller reads the results at the offsets its builder returned."""
    var arena: HostZeroArena
    var store: HostZeroArena
    var store_words: Int

    def __init__(out self, var arena: HostZeroArena, var store: HostZeroArena, store_words: Int):
        self.arena = arena^
        self.store = store^
        self.store_words = store_words

    def address(self) -> Int:
        """The arena's address (the door's `ran[0][1]`)."""
        return Int(self.arena.unsafe_ptr())

    def store_address(self) -> Int:
        """The output region's address (0: none)."""
        if self.store_words > 0:
            return Int(self.store.unsafe_ptr())
        return 0


def _in_out(prog: EncProgram, offset: Int, words: Int) -> Bool:
    # Whether a stage rewrites the input record at `offset` (the door's rule: an in-out input is never put directly).
    for j in range(len(prog.inout_ranges) // 2):  # driver-loop: over the program's in-out input ranges (a few)
        if prog.inout_ranges[2 * j] == offset and prog.inout_ranges[2 * j + 1] == offset + words:
            return True
    return False


def fn_prog_run(route: DeviceRoute, mut prog: EncProgram, owners: List[Int]) raises -> FnProgRun:
    """Run `prog` once on `route`'s x_prep transport (module note). `owners[k]` is the address of the native words
    of owner k (the owner index a builder recorded with `enc_input`, as the door's `EncProg.own` returned it: 0, 1,
    ... in the order the caller owned them); owner -1 is the program's own words. Returns the run's storage."""
    return _run(route, prog, owners, List[Int]())


def _kept_place(inputs: List[XprepRunInput], offset: Int) -> Int:
    # Where a record at arena `offset` stands among the ascending records.
    var at = len(inputs)
    while at > 0 and inputs[at - 1].offset > offset:  # small-loop(the program's records: a handful)
        at -= 1
    return at


def fn_prog_run_kept(route: DeviceRoute, mut prog: EncProgram, owners: List[Int], sources: List[Int],
                     kept: List[Int]) raises -> FnProgRun:
    """`fn_prog_run` with words that stay on the device (lane w891, x_prep/fn_prog_lent.mojo; both lists empty: the ordinary
    run). `sources[k]`: the resident slot that holds owner k's words, -1 (or no entry) for the host words of `owners[k]`.
    `kept`: three words an answer that is copied into a slot and never downloaded: its arena offset, its words, the slot."""
    if len(sources) == 0:
        return _run(route, prog, owners, kept)
    var words = owners.copy()
    for k in range(min(len(sources), len(words))):  # small-loop(the program's owners: a handful, in a call that was lent one)
        if sources[k] >= 0:
            words[k] = fold_x_word(sources[k])
    return _run(route, prog, words, kept)


def _run(route: DeviceRoute, mut prog: EncProgram, owners: List[Int], kept: List[Int]) raises -> FnProgRun:
    """The one run. ONE FORM of an owner's words: a host address, or, negative, the hand-off word (core/fold_x_word.mojo) of the
    resident slot that holds them. Every array is given its form before the run, so an entry reads the array that another entry
    of this library left in a slot (x_prep/stats_masked_run.mojo) as it reads the caller's own. (Audit w1241a: the test of the
    word stands in the place of the test of the list `sources`, so a run over host arrays tests an input as often as it did.)"""
    prog.check_bound()
    var flags = route.flags
    var has_out_or_scratch = (flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0
    var ranges = (prog.scratch_size == 0 or has_out_or_scratch) and (flags & PREP_ROUTE_RANGES) != 0
    var dev_put = (flags & PREP_ROUTE_DEV_PUT) != 0
    var inputs = List[XprepRunInput](capacity=len(prog.inputs))
    for i in range(len(prog.inputs)):  # driver-loop: over the program's input records (a handful)
        var record = prog.inputs[i]
        if record.owner < 0:
            inputs.append(XprepRunInput(record.offset, record.words, record.address, -1, False, 0, False, 0, 0, 0))
            continue
        if record.owner >= len(owners):
            raise Error("RuntimeError: mojolearn core: a function program names owner " + String(record.owner)
                + " of " + String(len(owners)))
        if owners[record.owner] < 0:  # (a host address is never negative)
            inputs.append(XprepRunInput(record.offset, record.words, 0, fold_x_slot(owners[record.owner]), False, 0, False, 0, 0, 0))
            continue
        var put = (ranges and dev_put and record.words >= _PUT_WORDS
                   and not _in_out(prog, record.offset, record.words))
        inputs.append(XprepRunInput(record.offset, record.words, owners[record.owner], -1, put,
                                    record.words if put else 0, False, 0, 0, 0))
    for k in range(len(kept) // 3):  # small-loop(the answers that stay: none in an ordinary run)
        inputs.insert(_kept_place(inputs, kept[3 * k]),
                      XprepRunInput(kept[3 * k], kept[3 * k + 1], 0, -kept[3 * k + 2] - 2, False, 0, False, 0, 0, 0))
    var arena = HostZeroArena(max(_enc_arena_words(prog, flags), 1))
    var store = HostZeroArena(unallocated=True)
    var output = 0
    if prog.out_words > 0:
        store = HostZeroArena(prog.out_words)
        output = Int(store.unsafe_ptr())
    var call = MemberCall(route)  # `_execute_at` reads `route.flags` and `route.second` only
    var at = MutPointer[MemberCall, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=call)))
    _execute_at(at, Int(arena.unsafe_ptr()), prog.host, prog.scratch_size, output, prog.out_words,
                prog.stage_words(), inputs, prog.inout_ranges)
    _ = call
    _ = len(owners)  # the owners' words are the caller's, alive past the run
    return FnProgRun(arena^, store^, prog.out_words)
