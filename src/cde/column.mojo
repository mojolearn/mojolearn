# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A RUN OF THIS FAMILY ASKS OF ITS COLUMN, and the host's answer (cde/column_device.mojo has the device's). Every body of the
family is a `CdeCell`: the work of ONE item, written once; `cells` runs the items, a thread each on a device, over the cores on the host.
The drivers (cde/run.mojo, cde/entry.mojo, cde/neural_run.mojo) are written once over the trait.

A `Words` names words where the column computes: device memory, or the host's. An input a session lent, and an answer that stays, are such
words themselves. What a column rents lives until `finish`. CARE: `cells` is one launch or one split over the cores; nothing per
item but the item's own body."""
from core.fn_f5_shared import f5_words32
from core.host_column import host_items
from pkpd.bodies import FPtr, IPtr


struct Words(ImplicitlyCopyable, Movable):
    """`count` words at address `at` of the column's memory; 0: none."""

    var at: Int
    var count: Int

    def __init__(out self):
        self.at = 0
        self.count = 0

    def __init__(out self, at: Int, count: Int):
        self.at = at
        self.count = count

    def part(self, first: Int, count: Int) -> Words:
        return Words(self.at + 4 * first, count)


struct CdeArgs(ImplicitlyCopyable, Movable):
    """The arrays of one launch: eight of float32 words, two of int32."""

    var a: Words
    var b: Words
    var c: Words
    var d: Words
    var e: Words
    var f: Words
    var g: Words
    var h: Words
    var p: Words
    var q: Words

    def __init__(out self):
        self.a = Words()
        self.b = Words()
        self.c = Words()
        self.d = Words()
        self.e = Words()
        self.f = Words()
        self.g = Words()
        self.h = Words()
        self.p = Words()
        self.q = Words()


trait CdeCell:
    """The work of one item. `item`: its number in the whole run; `slot`: its number in this launch, whose workspace it has; `k`: a whole
    number of the launch."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        ...


trait CdeColumn(Movable):
    def rent(mut self, words: Int) raises -> Words:
        """Float32 words of the run's own, their values not set."""
        ...

    def rent_ints(mut self, words: Int) raises -> Words:
        ...

    def put(mut self, values: List[Float32]) raises -> Words:
        """The host's numbers where the column reads them."""
        ...

    def put_ints(mut self, values: List[Int]) raises -> Words:
        ...

    def lend(mut self, address: Int, count: Int, there: Bool) raises -> Words:
        """An input the caller gave: `there`, on the device already."""
        ...

    def answer(mut self, address: Int, count: Int, there: Bool) raises -> Words:
        """Where a run writes an answer whose place is `address`."""
        ...

    def land(mut self, words: Words, address: Int, there: Bool) raises:
        """An answer's end: its words at `address`, once `finish` has returned."""
        ...

    def home_ints(mut self, words: Words) raises -> Int:
        """The host address of the ints as the launches before left them, valid until the next call of this function."""
        ...

    def cells[F: CdeCell](mut self, count: Int, first: Int, k: Int, args: CdeArgs, work: Int) raises:
        """Items first .. first + count - 1. `work`: their scalar operations together, for the host's task count."""
        ...

    def finish(mut self) raises:
        """Every launch has run and every answer is written; what was rented is given back."""
        ...


@always_inline
def _f(w: Words) -> FPtr:
    return FPtr(unsafe_from_address=w.at)


@always_inline
def _i(w: Words) -> IPtr:
    return IPtr(unsafe_from_address=w.at)


struct CdeHost(CdeColumn):
    """The host column: its own words are lists, whose buffers do not move while more are rented."""

    var floats: List[List[Float32]]
    var ints: List[List[Int32]]
    var spare: Words  # what an array that a launch does not have points at; never read

    def __init__(out self) raises:
        self.floats = List[List[Float32]]()
        self.ints = List[List[Int32]]()
        self.spare = Words()
        self.spare = self.rent(1)

    def rent(mut self, words: Int) raises -> Words:
        var made = List[Float32](unsafe_uninit_length=max(words, 1))
        var at = Int(made.unsafe_ptr())
        self.floats.append(made^)
        return Words(at, words)

    def rent_ints(mut self, words: Int) raises -> Words:
        var made = List[Int32](length=max(words, 1), fill=Int32(0))
        var at = Int(made.unsafe_ptr())
        self.ints.append(made^)
        return Words(at, words)

    def put(mut self, values: List[Float32]) raises -> Words:
        var made = values.copy()
        if len(made) == 0:
            made.append(Float32(0))
        var at = Int(made.unsafe_ptr())
        self.floats.append(made^)
        return Words(at, len(values))

    def put_ints(mut self, values: List[Int]) raises -> Words:
        var kept = self.rent_ints(len(values))
        for k in range(len(values)):  # admission: the call's ints
            f5_words32(kept.at)[unsafe_offset=k] = Int32(values[k])
        return kept

    def lend(mut self, address: Int, count: Int, there: Bool) raises -> Words:
        return Words(address, count)

    def answer(mut self, address: Int, count: Int, there: Bool) raises -> Words:
        return Words(address, count)

    def land(mut self, words: Words, address: Int, there: Bool) raises:
        pass

    def home_ints(mut self, words: Words) raises -> Int:
        return words.at

    def cells[F: CdeCell](mut self, count: Int, first: Int, k: Int, args: CdeArgs, work: Int) raises:
        var w = args
        var spare = self.spare.at
        if w.a.at == 0:
            w.a.at = spare
        if w.b.at == 0:
            w.b.at = spare
        if w.c.at == 0:
            w.c.at = spare
        if w.d.at == 0:
            w.d.at = spare
        if w.e.at == 0:
            w.e.at = spare
        if w.f.at == 0:
            w.f.at = spare
        if w.g.at == 0:
            w.g.at = spare
        if w.h.at == 0:
            w.h.at = spare
        if w.p.at == 0:
            w.p.at = spare
        if w.q.at == 0:
            w.q.at = spare

        def task(t: Int) {imm w, imm first, imm k}:
            F.run(first + t, t, k, _f(w.a), _f(w.b), _f(w.c), _f(w.d), _f(w.e), _f(w.f), _f(w.g), _f(w.h), _i(w.p), _i(w.q))

        host_items(task, count, max(work, 1))

    def finish(mut self) raises:
        self.floats.clear()
        self.ints.clear()
