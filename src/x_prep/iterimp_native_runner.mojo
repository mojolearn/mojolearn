# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NATIVE ITERATIVEIMPUTER RUNNER (lane L7f, wave 6). Its caller is IterativeImputer's fit and transform
(x_prep/meta_iterimp_run.mojo). No Python (tools/python_free_dirs.sh).

`IterImpNativeRunner` is the `IterImpRunner` (x_prep/iterimp_run.mojo) of a member call. What it moves, and
from where (every route the door's runner had, in the member form the prep member already runs):
  * a program run: the door's `xprep_run_records` (bindings/x_prep_native_owner_door.mojo: UNPACK of each
    input record, `xprep_execute` with the GIL released, `xprep_release`) is the prep member's typed form
    `_execute_at` (x_prep/prep_x_record.mojo: the same transport call and cleanup over the route's x_prep entry),
    called here unchanged; the caller of the META FIT has released the GIL (THE GIL RULE);
  * owner 0, the operation's X: THE DOOR'S RULES line for line (`_x_input`, with the door's file:line; lane
    ENS2 replaced the prep member's `_x_record` rules used before, which differ in three edge cases): a
    resident slot in the thread's scope, a DeviceRows fold taken on the device out of the resident or put
    base, else X copied into the arena or put directly when large, over the call's X / row index / scope /
    pin (THE PIN RULE: a cache that keeps `pin` writes `pin_kept`, `pin_kept()`);
  * owner k >= 1: the native buffer at `seconds[k - 1]`, put on the device directly when as large as a
    caller put and not in-out (the door's XPREP_OWNER_NATIVE rule); -1: the program's own words;
  * the arena and output store of each run: the door allocated them as Python storage (`xprep_storage`:
    a mapped anonymous block when large, else zeroed words) and kept them in `held` until `release`; here
    they are libc `calloc` words (fresh zero pages mapped on first touch, as `HostZeroArena` and the door's
    mapped storage: no fill pass), owned per handle until `release`, `keep` (handed to the caller's state,
    which frees them with `iterimp_words_free`: the fitted vectors and the result the PACK publishes are views
    of them, as the door's `xprep_take` views kept its storage alive) or `free_all`;
  * a member operation of a supplied estimator's rounds: `member_call`, the GIL already released by the
    META FIT's caller for a kind that allows it (the door's runner released it per call).

Per site: loop = one public fit / transform (its programs one after the other, serial by nature: each reads
what the one before wrote, x_prep/iterimp_run.mojo module note); per program: the door's work, minus the
Python storage objects and records; per member call: the same `member_call`.
"""
from std.ffi import external_call, c_size_t
from core.abi.abi_core import MemberPlan, MemberCall, member_call
from core.member_dtypes import MEMBER_I64
from x_prep.prep_encode_prog_run import EncProgram
from x_prep.x_prep_native_owner_run import XprepRunInput
# audit w1027a (core/member_abi.mojo MEMBER_FIT_OUTPUT_SLOT): the fit's own training output kept in a slot this runner
# makes (`IterImpNativeRunner.want_rows`, `kept`)
from x_prep.x_prep_native_owner_run import xprep_slot_record
from core.fold_x_word import fold_x_slot, fold_x_word
from core.io.io_core import MemberHandoff, member_handoff_new, member_handoff_free, member_handoffs_free
from x_prep.prep_x_record import (
    PrepXHeld, _resident_of, _fold_rows, _execute_only_at, _enc_arena_words, _PUT_WORDS,
    PREP_ROUTE_OUT, PREP_ROUTE_SCRATCH, PREP_ROUTE_RANGES, PREP_ROUTE_DEV_PUT, PREP_ROUTE_TAKE_ROWS,
)
from x_prep.iterimp_run import IterImpRunner

comptime _RunnerBytes = MutPointer[UInt8, MutUntrackedOrigin]
comptime _RunnerCall = MutPointer[MemberCall, MutUntrackedOrigin]


def iterimp_words(words: Int) raises -> Int:
    """`max(words, 1)` zeroed float32 words from libc `calloc` (the `HostZeroArena` rule): their address, owned
    by the caller, freed with `iterimp_words_free`."""
    var raw = external_call["calloc", Optional[_RunnerBytes]](c_size_t(max(words, 1)), c_size_t(4))
    if not raw:
        raise Error("MemoryError: x_prep: the program arena could not be allocated")
    return Int(raw.value())


def iterimp_words_free(address: Int):
    """Free words from `iterimp_words` (0: nothing). Never raises."""
    if address != 0:
        external_call["free", NoneType](_RunnerBytes(unsafe_from_address=address))


struct IterImpNativeRunner(IterImpRunner, Movable):
    """The runner of one IterativeImputer member operation (module note). `call` carries the operation's X
    (`x`, `row_index`), the caller's `scope` and `pin`, and the x_prep route of the operation's image
    (`route.flags`: PREP_ROUTE_*; `route.second`: the x_prep transport entry), the words the prep member's
    `_x_record` / `_execute_at` read. Per handle: the arena's and the output store's addresses (0: none or
    released) and their word counts."""
    var call: MemberCall
    var held: PrepXHeld
    var folded: Bool
    var fold_indices: Int
    var arenas: List[Int]
    var arena_words: List[Int]
    var stores: List[Int]
    var store_words: List[Int]
    # THE FIT'S OWN OUTPUT IN A SLOT (audit w1027a; core/member_abi.mojo MEMBER_FIT_OUTPUT_SLOT). `want_rows` (0: not
    # asked; set by a FIT whose caller hands its next step that output on the device): the output's rows. The run of
    # the program that writes that output (`EncProgram.mark_result`) then makes `kept`, a slot of the hand-off store of
    # rows x (the marked words / rows), and the device copies the output's words into it when the program has run
    # (`xprep_slot_record`): none of them is uploaded again. The runner owns `kept` (freed by `free_all`) until the
    # FIT's caller swaps it out. One slot a fit at most
    var want_rows: Int
    var kept: MemberHandoff
    # (lane w1132c) `into_slot`: the hand-off slot the operation's answer goes into (-1: none); `unread`: nobody reads that
    # answer (a plain fit's). `left`: the answers one program left in a slot for the next (`leave`), freed by `free_all`
    var into_slot: Int
    var unread: Bool
    var left: List[MemberHandoff]

    def __init__(out self, var call: MemberCall):
        self.call = call^
        self.held = PrepXHeld()
        self.folded = False
        self.fold_indices = 0
        self.arenas = List[Int]()
        self.arena_words = List[Int]()
        self.stores = List[Int]()
        self.store_words = List[Int]()
        self.want_rows = 0
        self.kept = MemberHandoff()
        self.into_slot = -1
        self.unread = False
        self.left = List[MemberHandoff]()

    def _call_ptr(mut self) -> _RunnerCall:
        return _RunnerCall(unsafe_from_address=Int(Pointer(to=self.call)))

    def _x_input(mut self, offset: Int, words: Int, in_out: Bool, ranges: Bool) raises -> XprepRunInput:
        """X (owner 0) as the program's input record at `offset` (`words`: the rows the operation reads times
        X's width), by THE DOOR'S RULES, line for line (lane ENS2 audit of step 1: the prep member's
        `_x_record` rules it used before differ from the door's in three cases: an X put without the range
        runner, an in-out X put, and a range runner with no output or scratch entry):
        bindings/x_prep_native_owner_door.mojo `xprep_run_records` :345-384 (at ececfa32c1). With `ranges` (the
        program's range runner, :308) and X not in-out (:361): a resident copy in the caller's scope (:362-374:
        `xprep_resident` needs the image's put, :195-198; the floor applies to a whole X, not to a fold's
        base, :165-168; here `_resident_of` over `call.scope` / `call.pin`, THE PIN RULE), else the direct
        put of a fold's base or of a whole X of at least `_PUT_WORDS` (:375-377); a fold (`call.row_index`,
        the door's record kind 1, bindings/x_prep_native_owner_door.mojo `xprep_values` :124-134: its int64
        row numbers) is taken on the device out of that copy (:378-381). Otherwise X is copied into the arena
        (:382-384). The fold's rows are the caller's int64 words as the door handed them (no host pass);
        an int32 index (never handed by the adapter) is widened once per operation (`_fold_rows`)."""
        if self.call.x.data < 0:
            # (lane w1132c) X in the caller's hand-off slot: the program reads it there, which the runner never frees
            if not ranges:
                raise Error("TypeError: an IterativeImputer member reads a hand-off X on an image with the range runner")
            return XprepRunInput(offset, words, 0, fold_x_slot(self.call.x.data), False, 0, False, 0, 0, 0)
        var c = self._call_ptr()
        var flags = self.call.route.flags
        var dev_put = (flags & PREP_ROUTE_DEV_PUT) != 0
        var d = self.call.x.cols
        var rows = self.call.row_index.rows > 0
        var base_words = self.call.x.rows * d
        var source = -1
        var put = False
        var put_words = 0
        var indices = 0
        var n_rows = 0
        var cols = 0
        if ranges and not in_out:
            var extent = base_words if rows else words
            source = _resident_of(c, self.call.x.data, extent, rows, False) if dev_put else -1
            if source < 0 and dev_put and (rows or words >= _PUT_WORDS):
                put = True
                put_words = extent
            if rows:
                if not self.folded:
                    self.fold_indices = (self.call.row_index.data if self.call.row_index.dtype == MEMBER_I64
                                         else _fold_rows(c, self.held, False))
                    self.folded = True
                indices = self.fold_indices
                n_rows = self.call.row_index.rows
                cols = d
        var address = 0
        if put or (source < 0 and not rows):
            address = self.call.x.data
        return XprepRunInput(offset, words, address, source, put, put_words, rows, indices, n_rows, cols)

    def run(mut self, mut prog: EncProgram, seconds: List[Int]) raises -> Int:
        prog.check_bound()
        # The program's range runner (bindings/x_prep_native_owner_door.mojo `xprep_run_records` :307-308: the
        # route words the door read from the image's entries, here `call.route.flags`).
        var flags = self.call.route.flags
        var has_out_or_scratch = (flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0
        var ranges = (prog.scratch_size == 0 or has_out_or_scratch) and (flags & PREP_ROUTE_RANGES) != 0
        var dev_put = (flags & PREP_ROUTE_DEV_PUT) != 0
        var inputs = List[XprepRunInput](capacity=len(prog.inputs))
        for i in range(len(prog.inputs)):  # driver-loop: over the program's input records
            var record = prog.inputs[i]
            var in_out = False
            for j in range(len(prog.inout_ranges) // 2):  # driver-loop: over the program's in-out input ranges
                if (prog.inout_ranges[2 * j] == record.offset
                        and prog.inout_ranges[2 * j + 1] == record.offset + record.words):
                    in_out = True
            if record.owner == 0:
                inputs.append(self._x_input(record.offset, record.words, in_out, ranges))
            elif record.owner < 0:
                # the program's own words: copied into the arena (`xprep_run_records` :332-343, owner -1)
                inputs.append(XprepRunInput(record.offset, record.words, record.address, -1, False, 0, False, 0, 0,
                                            0))
            elif seconds[record.owner - 1] < 0:
                # (lane w1132c) an answer an earlier program left in a slot (`leave`)
                inputs.append(XprepRunInput(record.offset, record.words, 0, fold_x_slot(seconds[record.owner - 1]), False,
                                            0, False, 0, 0, 0))
            else:
                # a RUN-held native buffer (the door's XPREP_OWNER_NATIVE record, its runner :286-287): as large
                # as a direct caller put, and not in-out, it goes on the device the same way (`xprep_run_records`
                # :336-343, the measured direct put: TOMBSTONE MOJOLEARN_XPREP_FAST_DIRECT_OFF there)
                var native_put = ranges and dev_put and record.words >= _PUT_WORDS and not in_out
                inputs.append(XprepRunInput(record.offset, record.words, seconds[record.owner - 1], -1, native_put,
                                            record.words if native_put else 0, False, 0, 0, 0))
        for k in range(len(prog.slot_output) // 3):  # small-loop(the answers left in slots, one at most)
            xprep_slot_record(inputs, prog.slot_output[3 * k], prog.slot_output[3 * k + 1], prog.slot_output[3 * k + 2])
        var in_slot = len(prog.slot_output) > 0
        if self.into_slot >= 0 and prog.result_words > 0:
            # (lane w1132c) the operation's answer into the slot its caller handed
            if not ranges or prog.result_at < 0:
                raise Error("TypeError: an IterativeImputer member leaves its answer in a slot on an image with the range runner")
            xprep_slot_record(inputs, prog.result_at, prog.result_words, self.into_slot)
            in_slot = True
        elif self.want_rows > 0 and prog.result_words > 0:
            # audit w1027a: asked for the fit's own output in a slot, and this program writes it (one test for every
            # other run of every other operation: `want_rows` is 0). Kept only where the image's range runner copies an
            # answer into a slot (the routes whose transform leaves a hand-off dst in its slot, x_prep/prep_member.mojo
            # CAPABILITIES: the put, the ranges, an output or scratch entry) and the output is arena words; otherwise
            # nothing is made and the FIT's caller puts the host result up once, counted
            var cols = prog.result_words // self.want_rows
            if (ranges and dev_put and has_out_or_scratch and prog.result_at >= 0 and not self.kept.given()
                    and cols * self.want_rows == prog.result_words):
                self.kept = member_handoff_new(self.call.route, self.want_rows, cols)
                xprep_slot_record(inputs, prog.result_at, prog.result_words, self.kept.slot)
                in_slot = True
        # (lane w1132c) WHAT COMES HOME of a program that says it (`EncProgram.bring_home`): the words named, and the
        # operation's own answer where its caller reads it on the host: not one left in a slot, nor a plain fit's, which
        # nobody reads. At least one word, for the range runner takes a range
        if prog.only and not in_slot and prog.result_words > 0 and not self.unread:
            prog.bring_home(prog.result_at, prog.result_words)
        if prog.only and len(prog.wanted) == 0:
            prog.bring_home(0, 1)
        var words = _enc_arena_words(prog, self.call.route.flags)
        var arena = iterimp_words(words)
        var store = 0
        try:
            if prog.out_words > 0:
                store = iterimp_words(prog.out_words)
            _execute_only_at(self._call_ptr(), arena, prog.host, prog.scratch_size, store, prog.out_words,
                             prog.stage_words(), inputs, prog.inout_ranges, prog.only and ranges, prog.wanted)
        except error:
            iterimp_words_free(arena)
            iterimp_words_free(store)
            raise error^
        self.arenas.append(arena)
        self.arena_words.append(max(words, 1))
        self.stores.append(store)
        self.store_words.append(prog.out_words)
        return len(self.arenas) - 1

    def leave(mut self, words: Int) raises -> Int:
        var flags = self.call.route.flags
        if (words < 1 or (flags & PREP_ROUTE_RANGES) == 0 or (flags & PREP_ROUTE_DEV_PUT) == 0
                or (flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) == 0):
            return 0
        self.left.append(member_handoff_new(self.call.route, words, 1))
        return fold_x_word(self.left[len(self.left) - 1].slot)

    def drop(mut self, word: Int):
        if word >= 0:
            return
        for k in range(len(self.left)):  # small-loop(the slots alive between two programs: a handful)
            if self.left[k].slot == fold_x_slot(word):
                try:
                    member_handoff_free(self.left[k])
                except:
                    pass  # (`free_all` meets a slot already given up; the store keeps it)
                _ = self.left.pop(k)
                return

    def words(self, handle: Int) -> Int:
        return self.arenas[handle]

    def store(self, handle: Int) -> Int:
        """The address of the handle's output store (the output region's words; 0: none)."""
        return self.stores[handle]

    def release(mut self, handle: Int):
        iterimp_words_free(self.arenas[handle])
        iterimp_words_free(self.stores[handle])
        self.arenas[handle] = 0
        self.stores[handle] = 0

    def keep(mut self, handle: Int) -> Tuple[Int, Int]:
        """The handle's (arena, store) addresses, handed to the caller, who frees them with
        `iterimp_words_free` (the runner no longer frees them)."""
        var kept = (self.arenas[handle], self.stores[handle])
        self.arenas[handle] = 0
        self.stores[handle] = 0
        return kept

    def free_all(mut self):
        """Free every arena and store the runner still owns (after the operation, on every path)."""
        for h in range(len(self.arenas)):  # driver-loop: over the operation's runs (one arena and store each)
            iterimp_words_free(self.arenas[h])
            iterimp_words_free(self.stores[h])
            self.arenas[h] = 0
            self.stores[h] = 0
        _ = member_handoffs_free(self.left)  # (lane w1132c; the operation's own refusal stands)
        if self.kept.given():  # (audit w1027a: a slot the FIT's caller did not take: a FIT that raised)
            try:
                member_handoff_free(self.kept)
            except:
                pass  # (the operation's own refusal stands; the store keeps the slot)

    def pin_kept(self) -> Bool:
        """THE PIN RULE: a scope cache kept the call's X reference during a run (`_resident`)."""
        return self.call.pin_kept != 0

    def member(mut self, plan: MemberPlan, operation: Int, mut call: MemberCall) raises -> Int:
        # THE GIL RULE: the META FIT's caller released the GIL for a kind that allows it.
        return member_call(plan.member, operation, call)
