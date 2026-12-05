# SPDX-License-Identifier: Apache-2.0
"""THE NATIVE ITERATIVEIMPUTER RUNNER (lane L7f, wave 6: step 1 of the IterativeImputer conversion; the
resume point is in pyout-w4-L7-RESULT.md `# wave 6d`). NOT YET CALLED: its caller is the META ITERIMP kind
(core/ensemble_member.mojo, step 2), which replaces the door's `_DoorRunner`
(bindings/prep_iterimp_native_door.mojo). No Python (tools/python_free_dirs.sh).

`IterImpNativeRunner` is the `IterImpRunner` (x_prep/iterimp_run.mojo) of a member call. What it moves, and
from where (every route the door's runner had, in the member form the prep member already runs):
  * a program run: the door's `xprep_run_records` (bindings/x_prep_native_owner_door.mojo: UNPACK of each
    input record, `xprep_execute` with the GIL released, `xprep_release`) is the prep member's typed form
    `_execute_at` (core/prep_x_record.mojo: the same transport call and cleanup over the route's x_prep entry),
    called here unchanged; the caller of the META FIT has released the GIL (THE GIL RULE);
  * owner 0, the operation's X: the door's rules for X (a resident slot in the thread's scope, a DeviceRows
    fold taken on the device out of the resident or put base, else the fold gathered on the host, else X
    copied into the arena or put directly when large) are the prep member's `_x_record` rules over the call's
    X / row index / scope / pin (THE PIN RULE: a cache that keeps `pin` writes `pin_kept`, `pin_kept()`); the
    fold's row numbers are checked, widened or gathered ONCE per operation (`held`), as the door's
    `xprep_values` admitted X once, not once per program;
  * owner k >= 1: the native buffer at `seconds[k - 1]`; -1: the program's own words;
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
from core.member_abi import MemberPlan, MemberCall, member_call
from bindings.prep_encode_prog_run import EncProgram
from bindings.x_prep_native_owner_run import XprepRunInput
from core.prep_x_record import (
    PrepXHeld, _resident_of, _fold_rows, _execute_at, _enc_arena_words, _PUT_WORDS,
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

    def __init__(out self, var call: MemberCall):
        self.call = call^
        self.held = PrepXHeld()
        self.folded = False
        self.fold_indices = 0
        self.arenas = List[Int]()
        self.arena_words = List[Int]()
        self.stores = List[Int]()
        self.store_words = List[Int]()

    def _call_ptr(mut self) -> _RunnerCall:
        return _RunnerCall(unsafe_from_address=Int(UnsafePointer(to=self.call)))

    def _x_input(mut self, offset: Int, words: Int, in_out: Bool) raises -> XprepRunInput:
        """X as the program's input record at `offset` (`words`: the rows the operation reads times X's
        width): core/prep_x_record.mojo `_x_record`'s rules and order, the fold's rows checked, widened or
        gathered once per operation (`held`, `fold_indices`)."""
        var c = self._call_ptr()
        var flags = self.call.route.flags
        var device = ((flags & PREP_ROUTE_DEV_PUT) != 0 and (flags & PREP_ROUTE_RANGES) != 0
                      and (flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0 and not in_out)
        var d = self.call.x.cols
        var base_words = self.call.x.rows * d
        if self.call.row_index.rows > 0:
            var n = self.call.row_index.rows
            if device and (flags & PREP_ROUTE_TAKE_ROWS) != 0:
                if not self.folded or self.fold_indices == 0:
                    self.fold_indices = _fold_rows(c, self.held, False)
                    self.folded = True
                # X's resident copy (`_resident_of` over `call.x` and `call.pin`: the old `_resident(c, words,
                # rows)`, lane pyout-w6-L6e).
                var source = _resident_of(c, self.call.x.data, base_words, True, False)
                return XprepRunInput(offset, words, self.call.x.data, source, source < 0, base_words, True,
                                     self.fold_indices, n, d)
            if len(self.held.gathered) == 0:
                _ = _fold_rows(c, self.held, True)
            var put_rows = (flags & PREP_ROUTE_DEV_PUT) != 0 and words >= _PUT_WORDS
            return XprepRunInput(offset, words, Int(self.held.gathered.unsafe_ptr()), -1, put_rows, words, False, 0,
                                 0, 0)
        if device:
            var source = _resident_of(c, self.call.x.data, base_words, False, False)
            if source >= 0:
                return XprepRunInput(offset, words, 0, source, False, 0, False, 0, 0, 0)
        var put = (flags & PREP_ROUTE_DEV_PUT) != 0 and words >= _PUT_WORDS
        return XprepRunInput(offset, words, self.call.x.data, -1, put, words, False, 0, 0, 0)

    def run(mut self, mut prog: EncProgram, seconds: List[Int]) raises -> Int:
        prog.check_bound()
        var inputs = List[XprepRunInput](capacity=len(prog.inputs))
        for i in range(len(prog.inputs)):  # driver-loop: over the program's input records
            var record = prog.inputs[i]
            if record.owner == 0:
                # X: never resident or device-gathered for an input a stage rewrites (the door's rule).
                var in_out = False
                for j in range(len(prog.inout_ranges) // 2):  # driver-loop: over the program's in-out input ranges
                    if (prog.inout_ranges[2 * j] == record.offset
                            and prog.inout_ranges[2 * j + 1] == record.offset + record.words):
                        in_out = True
                inputs.append(self._x_input(record.offset, record.words, in_out))
            else:
                var address = record.address if record.owner < 0 else seconds[record.owner - 1]
                inputs.append(XprepRunInput(record.offset, record.words, address, -1, False, 0, False, 0, 0, 0))
        var words = _enc_arena_words(prog, self.call.route.flags)
        var arena = iterimp_words(words)
        var store = 0
        try:
            if prog.out_words > 0:
                store = iterimp_words(prog.out_words)
            _execute_at(self._call_ptr(), arena, prog.host, prog.scratch_size, store, prog.out_words,
                        prog.stage_words(), inputs, prog.inout_ranges)
        except error:
            iterimp_words_free(arena)
            iterimp_words_free(store)
            raise error^
        self.arenas.append(arena)
        self.arena_words.append(max(words, 1))
        self.stores.append(store)
        self.store_words.append(prog.out_words)
        return len(self.arenas) - 1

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

    def pin_kept(self) -> Bool:
        """THE PIN RULE: a scope cache kept the call's X reference during a run (`_resident`)."""
        return self.call.pin_kept != 0

    def member(mut self, plan: MemberPlan, operation: Int, mut call: MemberCall) raises -> Int:
        # THE GIL RULE: the META FIT's caller released the GIL for a kind that allows it.
        return member_call(plan.member, operation, call)
