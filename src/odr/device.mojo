# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ORTHOGONAL DISTANCE REGRESSION ON THE DEVICE COLUMN: `OdrDevice`, odr/column.mojo's interface over optimize/word_column.mojo `WordDevice`,
which holds the words, runs the launches and says how long each buffer lives. What is the family's own is an array of the caller turned on
the device: SciPy's (lead, n) into an observation's numbers side by side, and back. The data goes up once; a step brings home the few
numbers the driver decides by."""
from core.d64_words import dfrom_f32, dto_f32
from core.device_lent import answer_land, answer_words, lent_words
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from odr.cells import PW
from odr.column import OdrBody, OdrColumn
from optimize.quad_words import QuadArgs
from optimize.word_column import WORD_TPB, WordDevice, word_grid
from usermodel.arith import UF32P


def odr_load_kernel(src: UF32P, w: PW, at: Int64, lead: Int64, n: Int64):
    """Thread t: number t % lead of observation t // lead."""
    var t = launch_tid()
    if t >= Int(lead) * Int(n):
        return
    var i = t // Int(lead)
    w[unsafe_offset=Int(at) + t] = dfrom_f32(src[unsafe_offset=(t - i * Int(lead)) * Int(n) + i])


def odr_give_kernel(w: PW, dst: UF32P, at: Int64, lead: Int64, n: Int64):
    """Thread t: number t % lead of observation t // lead."""
    var t = launch_tid()
    if t >= Int(lead) * Int(n):
        return
    var i = t // Int(lead)
    dst[unsafe_offset=(t - i * Int(lead)) * Int(n) + i] = dto_f32(w[unsafe_offset=Int(at) + t])


def odr_turn_kernel(src: PW, dst: PW, base: Int64, lead: Int64, n: Int64, back: Int64):
    """`odr_load_kernel` (back 0) or `odr_give_kernel` (1) over 64-bit words, `base` the place in the column."""
    var t = launch_tid()
    if t >= Int(lead) * Int(n):
        return
    var i = t // Int(lead)
    var turned = (t - i * Int(lead)) * Int(n) + i
    if back != 0:
        dst[unsafe_offset=turned] = src[unsafe_offset=Int(base) + t]
    else:
        dst[unsafe_offset=Int(base) + t] = src[unsafe_offset=turned]


struct OdrDevice(OdrColumn):
    var on: WordDevice[OdrBody]

    def __init__(out self, var plans: List[UInt64], var singles: List[Float32], words: Int) raises:
        self.on = WordDevice[OdrBody](words, 1)
        self.on.programs(plans^, singles^)

    def put(mut self, at: Int, var values: List[UInt64]) raises:
        self.on.put(at, values^)

    def load(mut self, at: Int, address: Int, lead: Int, n: Int, there: Bool) raises:
        var count = lead * n
        if count < 1:
            return
        var src = lent_words[DType.float32](self.on.ctx, address, count, there)
        self.on.ctx.enqueue_function[odr_load_kernel](src.unsafe_ptr(), self.on.words.unsafe_ptr(), Int64(at), Int64(lead), Int64(n),
                                                      grid_dim=(word_grid(count), 1, 1), block_dim=(WORD_TPB, 1, 1))
        self.on.arrays.append(src^)

    def give(mut self, at: Int, lead: Int, n: Int, address: Int, there: Bool) raises:
        var count = lead * n
        if count < 1 or address == 0:
            return
        var dst = answer_words[DType.float32](self.on.ctx, address, count, there)
        self.on.ctx.enqueue_function[odr_give_kernel](self.on.words.unsafe_ptr(), dst.unsafe_ptr(), Int64(at), Int64(lead), Int64(n),
                                                      grid_dim=(word_grid(count), 1, 1), block_dim=(WORD_TPB, 1, 1))
        answer_land[DType.float32](self.on.ctx, dst, address, count, there, MEMBER_F32)
        self.on.arrays.append(dst^)

    def load_words(mut self, at: Int, address: Int, lead: Int, n: Int, there: Bool) raises:
        var count = lead * n
        if count < 1:
            return
        var src = lent_words[DType.uint64](self.on.ctx, address, count, there)
        self.on.ctx.enqueue_function[odr_turn_kernel](src.unsafe_ptr(), self.on.words.unsafe_ptr(), Int64(at), Int64(lead), Int64(n), Int64(0),
                                                      grid_dim=(word_grid(count), 1, 1), block_dim=(WORD_TPB, 1, 1))
        self.on.doubles.append(src^)

    def give_words(mut self, at: Int, lead: Int, n: Int, address: Int, there: Bool) raises:
        var count = lead * n
        if count < 1:
            return
        var dst = answer_words[DType.uint64](self.on.ctx, address, count, there)
        self.on.ctx.enqueue_function[odr_turn_kernel](self.on.words.unsafe_ptr(), dst.unsafe_ptr(), Int64(at), Int64(lead), Int64(n), Int64(1),
                                                      grid_dim=(word_grid(count), 1, 1), block_dim=(WORD_TPB, 1, 1))
        answer_land[DType.uint64](self.on.ctx, dst, address, count, there, MEMBER_F64)
        self.on.doubles.append(dst^)

    def run[CELL: Int](mut self, units: Int, slots: Int, singles: Int, work: Int, a: QuadArgs) raises:
        self.on.run[CELL](units, slots, singles, work, a)

    def take(mut self, at: Int, count: Int) raises -> List[UInt64]:
        return self.on.take(at, count)

    def finish(mut self) raises:
        self.on.finish()
