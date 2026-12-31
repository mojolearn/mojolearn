# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ARRAYS OF A STATISTICS CALL THAT LIE ON THE DEVICE, AND ITS ANSWERS (lane w1280): what every entry of scipy.stats' names does
with an array its schema marks "device_read". The mechanism is x_prep/fn_prog_lent.mojo's (slots of the resident store, answers the
runner copies device to device); this is its use by an entry that reads its request by address words.

IN: `array` and `samples`, once an array of the call, before the entry's function. A lent array's address word is replaced by its
slot's hand-off word (core/fold_x_word.mojo) in a copy of the request's addresses (`words`), and a program that names it as an owner
reads it there (x_prep/fn_prog_run.mojo `_run`: ONE FORM of an owner's words). Nothing else of the entry's function knows of it.
A float32 array given to a function that reads binary64 is widened on the device by the library's cast (core/lent_operand.mojo
`words_up`), exactly as the call's own cast widens a host array.
OUT: `put` names the field an arena region becomes, before the run; `run` is the one run; `land` copies the regions into the host
fields, and nothing where the call was lent an array: there every answer, a single number too, stays on the device.

CARE: once per call. A call over host arrays: one bit test an array (and one a sample of a list), and `put` / `land` do in two steps
what an allocation and a copy after the run did. State: none."""
from std.sys.info import size_of
from max.gpu.host import DeviceBuffer
from std.memory import unsafe_memcpy
from core.device_lent import device_view, is_lent_word, lent_address, lent_home, publish_words
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import FN_F64, FnIntPtr, FnResult, fn_ints, fn_item_bytes, fn_lent
from core.lent_operand import LENT_RECAST, words_up
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from x_prep.fn_prog_lent import FnProgLent
from x_prep.fn_prog_run import FnProgRun, fn_prog_run, fn_prog_run_kept, fn_select_plan
from x_prep.prep_encode_prog_run import EncProgram

#: the words of one item of a sample list's table: its address, its columns, its dtype, its shape block's address
comptime _ITEM_WORDS = 4

comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]


struct StatsLent(Movable):
    """One call's lent arrays and answers (module note)."""
    var there: FnProgLent
    #: the request's address words with a hand-off word for each lent array; empty while none is
    var request: List[Int]
    #: the sample lists' tables that hold a lent item, copied with its hand-off word
    var tables: List[List[Int64]]
    #: the float32 arrays widened for a function that reads binary64, and the words between two programs (`run_between`)
    var wide: List[DeviceBuffer[DType.uint64]]
    #: by answer of `put`: its arena offset, its field's address, its 4-byte words; of `answer_word` where it stays: its device
    #: address, its elements, its dtype (a call has answers of one kind)
    var placed: List[Int]

    def __init__(out self):
        self.there = FnProgLent()
        self.there.numbers = True
        self.request = List[Int]()
        self.tables = List[List[Int64]]()
        self.wide = List[DeviceBuffer[DType.uint64]]()
        self.placed = List[Int]()

    @always_inline
    def lends(self) -> Bool:
        """Whether an array of the call lies on the device."""
        return self.there.answers.there

    @always_inline
    def stay(mut self, said: Int):
        """The answers of a call that has no array stay on the device: `said` not 0 is what a session on a device says that keeps them
        (the schema's "device_answers"). Before the first `put`."""
        if said != 0:
            self.there.answers.there = True

    def word(mut self, address: Int, count: Int, dtype_word: Int, wide: Bool) raises -> Int:
        """The hand-off word of `count` elements lent at device `address`, read as float32 or (`wide`) as binary64."""
        self.there.answers.there = True
        if count <= 0:
            return address
        if not wide:
            return self.there.slots.word(address, count, True)
        if (dtype_word & ~DEVICE_ARRAY_BIT) == FN_F64:
            return self.there.slots.word(address, 2 * count, True)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
        else:
            var made = words_up[DType.uint64](sequence_ctx(), address, count, 1 | (1 << LENT_RECAST), 0)
            var at = Int(made.unsafe_ptr())
            self.wide.append(made^)
            return self.there.slots.word(at, 2 * count, True)

    def _own(mut self, a: FnIntPtr, addresses: Int):
        if len(self.request) == 0:
            for k in range(addresses):  # small-loop(the request's address words, in a call that was lent an array)
                self.request.append(a[unsafe_offset=k])

    def array(mut self, a: FnIntPtr, q: FnIntPtr, addresses: Int, slot: Int, rank_slot: Int, dtype_slot: Int,
              wide: Bool = False) raises:
        """The array at address `slot` of the request's `addresses`, its rank and extents at ints `rank_slot` and after, its dtype
        word at int `dtype_slot`."""
        if not on_device(q[unsafe_offset=dtype_slot]):
            return
        var count = 1
        for k in range(q[unsafe_offset=rank_slot]):  # small-loop(the array's axes)
            count *= q[unsafe_offset=rank_slot + 1 + k]
        self.given(a, addresses, slot, count, q[unsafe_offset=dtype_slot], wide)

    def given(mut self, a: FnIntPtr, addresses: Int, slot: Int, count: Int, dtype_word: Int, wide: Bool) raises:
        """`array` for a request that states an array's sizes another way: `count` elements at address `slot`."""
        if not on_device(dtype_word) or a[unsafe_offset=slot] == 0:
            return
        self._own(a, addresses)
        self.request[slot] = self.word(a[unsafe_offset=slot], count, dtype_word, wide)

    def samples(mut self, a: FnIntPtr, addresses: Int, slot: Int, wide: Bool = False) raises:
        """The list of arrays whose table is at address `slot`: a sample may be a host array beside one on the device."""
        var at = a[unsafe_offset=slot]
        if at == 0:
            return
        var n = Int(fn_lent[DType.int64](at, 1)[0])
        var given = fn_lent[DType.int64](at, 1 + n * _ITEM_WORDS)
        var lent = False
        for j in range(n):  # small-loop(the call's samples)
            lent = lent or on_device(Int(given[1 + _ITEM_WORDS * j + 2]))
        if not lent:
            return
        var table = List[Int64](capacity=len(given))
        for k in range(len(given)):  # small-loop(the samples' words)
            table.append(given[k])
        for j in range(n):  # small-loop(the call's samples)
            var item = 1 + _ITEM_WORDS * j
            var dtype_word = Int(given[item + 2])
            if not on_device(dtype_word):
                continue
            var block = Int(given[item + 3])
            var rank = Int(fn_lent[DType.int64](block, 1)[0])
            var extents = fn_lent[DType.int64](block + 8, rank)
            var count = 1
            for k in range(rank):  # small-loop(the sample's axes)
                count *= Int(extents[k])
            table[item] = Int64(self.word(Int(given[item]), count, dtype_word, wide))
            table[item + 2] = Int64(FN_F64) if wide else Int64(dtype_word & ~DEVICE_ARRAY_BIT)
        self._own(a, addresses)
        self.request[slot] = Int(table.unsafe_ptr())
        self.tables.append(table^)  # (its words do not move with the list that holds them)

    def words(self, a: FnIntPtr) -> FnIntPtr:
        """The address words the entry's function reads: the caller's own, or the copy. Asked once, after the last array."""
        return fn_ints(Int(self.request.unsafe_ptr())) if len(self.request) > 0 else a

    @staticmethod
    def home[D: DType](word: Int, count: Int) raises -> List[Scalar[D]]:
        """The `count` elements a request's address word names, brought to the host and COUNTED (core/device_lent.mojo `lent_home`), for
        a step whose schema says that the host reads them; none where the word is a host address, which the caller reads itself."""
        if not is_lent_word(word):
            return List[Scalar[D]]()
        return lent_home[D](lent_address(word, count * size_of[Scalar[D]]() // 4), count)

    def put(mut self, mut fields: FnResult, which: Int, shape: List[Int], at: Int) raises:
        """Field `which` of `shape` is the program's words from arena `at` on. Before the run."""
        var count = fn_item_bytes(fields.dtypes[which]) // 4
        for k in range(len(shape)):  # small-loop(the axes)
            count *= shape[k]
        self.placed.append(at)
        self.placed.append(self.there.answer(fields, which, shape, at))
        self.placed.append(count)

    def run(mut self, mut prog: EncProgram, owners: List[Int], mut fields: FnResult) raises -> FnProgRun:
        """The one run of the call's program, its answers `put` before it."""
        return self.there.run(fn_select_plan().route, prog, owners, fields)

    def run_for_words(self, mut prog: EncProgram, owners: List[Int]) raises -> FnProgRun:
        """The run of a program of which the entry reads a few words of its own (a count, a decision) before it stages the answers."""
        return fn_prog_run(fn_select_plan().route, prog, owners)

    def run_between(mut self, mut prog: EncProgram, owners: List[Int], at: List[Int], words: List[Int], mut there: List[Int]) raises -> FnProgRun:
        """The run of a program whose `words[k]` arena words at `at[k]` a further program of the call reads (one whose sizes the entry
        reads in this one): `there[k]` is their owner word for it. A call that was lent an array leaves them on the device, and
        none of them come home; else they are the arena's, which the caller keeps until the further run. No region is empty."""
        if not self.lends():
            var ran = fn_prog_run(fn_select_plan().route, prog, owners)
            for k in range(len(at)):  # small-loop(the regions handed on)
                there.append(ran.address() + 4 * at[k])
            return ran^
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
        else:
            var kept = List[Int]()
            for k in range(len(at)):  # small-loop(the regions handed on)
                var held = sequence_ctx().enqueue_create_buffer[DType.uint64]((words[k] + 1) // 2)
                var address = Int(held.unsafe_ptr())
                self.wide.append(held^)
                kept.append(at[k])
                kept.append(words[k])
                kept.append(self.there.slots.slot(address, words[k]))
                there.append(self.there.slots.word(address, words[k], True))
            return fn_prog_run_kept(fn_select_plan().route, prog, owners, List[Int](), kept)

    def again(mut self):
        """Before a further `put` of a call whose last run was not the answer (its fields are dropped by the caller): the places of that
        run's answers are forgotten."""
        self.placed = List[Int]()
        self.there.kept = List[Int]()
        self.there.made = List[Int]()

    def land(self, ran: FnProgRun):
        """The answers in their host fields; nothing for one that stayed. After the run's refusals."""
        for k in range(len(self.placed) // 3):  # small-loop(the call's answers)
            self.there.land(ran, self.placed[3 * k], self.placed[3 * k + 1], self.placed[3 * k + 2])

    def answer_word(mut self, mut fields: FnResult, which: Int, shape: List[Int]) raises -> Int:
        """Field `which` for an operation of another table, which writes an answer where an address word says (the scorecard's
        corrections): the hand-off word of the field's device words where the call was lent an array, else the host field's address.
        `close` ends such a call."""
        var made = len(self.there.answers.made)
        var to = self.there.answers.alloc(fields, which, shape)
        if len(self.there.answers.made) == made:
            return to
        var count = 1
        for k in range(len(shape)):  # small-loop(the axes)
            count *= shape[k]
        self.placed.append(to)
        self.placed.append(count)
        self.placed.append(fields.dtypes[which])
        return self.there.slots.word(to, (count * fn_item_bytes(fields.dtypes[which]) + 3) // 4, True)

    def carry(mut self, mut fields: FnResult, which: Int, shape: List[Int], there: Int, skip: Int = 0) raises:
        """Field `which`, whose `shape` the entry read in the run that wrote it: the words from word `skip` on of a region that `run_between`
        handed on (`there`), copied device to device where they stay, else out of the run's arena. `close` ends such a call."""
        var to = self.there.answers.alloc(fields, which, shape)
        var count = 1
        for k in range(len(shape)):  # small-loop(the axes)
            count *= shape[k]
        var words = count * fn_item_bytes(fields.dtypes[which]) // 4
        if words == 0:
            return
        if not is_lent_word(there):
            unsafe_memcpy(dest=_U32P(unsafe_from_address=to), src=_U32P(unsafe_from_address=there + 4 * skip), count=words)
            return
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = sequence_ctx()
            var target = device_view[DType.float32](ctx, to, words)
            var source = device_view[DType.float32](ctx, lent_address(there, skip + words) + 4 * skip, words)
            ctx.enqueue_copy(dst_buf=target, src_buf=source)
            _ = target^  # views: the field's and the region's owners keep the words past `close`
            _ = source^
            self.placed.append(to)
            self.placed.append(count)
            self.placed.append(fields.dtypes[which])

    def close(mut self, mut fields: FnResult) raises:
        """The answers of `answer_word` and `carry` that stayed, published and handed to `fields`. After the operation that wrote them."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if len(self.placed) > 0:
                var ctx = sequence_ctx()
                for k in range(len(self.placed) // 3):  # small-loop(the call's answers)
                    publish_words(ctx, self.placed[3 * k], self.placed[3 * k + 1], self.placed[3 * k + 2])
                ctx.synchronize()
        self.there.answers.give(fields)

    def keep(self):
        """Named after the entry's function: the slots, the widened arrays and the copied words live until then."""
        self.there.slots.keep()
        _ = len(self.wide)
        _ = len(self.tables)
        _ = len(self.request)
