# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device's side of cde/column.mojo: one kernel for every cell of the family, a thread an item, on the session's queue. A lent array is
read where it lies and an answer of such a call stays there (core/device_lent.mojo). What comes home is a trajectory's few ints
(`home_ints`) and the answers a caller on the host asked for."""
from std.math import ceildiv
from std.memory import unsafe_memcpy
from cde.column import CdeArgs, CdeCell, CdeColumn, Singles, WordCell, Words, word_singles
from core.device_lent import device_view, publish_words
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.session_context import sequence_ctx
from core.transfer import TRANSFER_TIER_IDENTICAL, transfer_download_i32_into, transfer_upload_list
from max.gpu.host import DeviceBuffer, DeviceContext
from pkpd.bodies import IPtr
from pkpd.width_steps import WPtr

comptime _INT_POOL = ("MojolearnCdeIntStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnCdeIntStagesFastV1")
comptime _TPB = 64
#: the 32-bit words behind the arrays a launch does not have, two each (one 64-bit word)
comptime _SPARES = 20


def cde_cell_kernel[F: WordCell](a: WPtr[F.W], b: WPtr[F.W], c: WPtr[F.W], d: WPtr[F.W], e: WPtr[F.W], f: WPtr[F.W], g: WPtr[F.W],
                                 h: WPtr[F.W], p: IPtr, q: IPtr, first: Int64, count: Int64, k: Int64):
    var t = launch_tid()
    if t < Int(count):
        F.run(Int(first) + t, t, Int(k), a, b, c, d, e, f, g, h, p, q)


struct CdeDevice(CdeColumn):
    var ctx: DeviceContext
    var floats: List[DeviceBuffer[DType.float32]]
    var ints: List[DeviceBuffer[DType.int32]]
    var sent: List[List[Int32]]  # the host's side of the ints' uploads
    var home: List[Int32]
    var spare: Int

    def __init__(out self) raises:
        self.ctx = sequence_ctx()
        self.floats = List[DeviceBuffer[DType.float32]]()
        self.ints = List[DeviceBuffer[DType.int32]]()
        self.sent = List[List[Int32]]()
        self.home = List[Int32]()
        self.spare = 0
        self.spare = self.rent(_SPARES).at

    def rent(mut self, words: Int) raises -> Words:
        var made = self.ctx.enqueue_create_buffer[DType.float32](max(words, 1))
        var at = Int(made.unsafe_ptr())
        self.floats.append(made^)
        return Words(at, words)

    def rent_ints(mut self, words: Int) raises -> Words:
        var made = self.ctx.enqueue_create_buffer[DType.int32](max(words, 1))
        var at = Int(made.unsafe_ptr())
        self.ints.append(made^)
        return Words(at, words)

    def put(mut self, values: List[Float32]) raises -> Words:
        return self.put_words(values)

    def put_words[W: DType, //](mut self, values: List[Scalar[W]]) raises -> Words:
        var count = len(values) * word_singles[W]()
        var given = List[Float32](unsafe_uninit_length=max(count, 1))  # (the words' bytes: an upload counts 32-bit ones)
        unsafe_memcpy(dest=given.unsafe_ptr().unsafe_bitcast[Scalar[W]](), src=values.unsafe_ptr(), count=len(values))
        var made = transfer_upload_list[DType.float32](self.ctx, given, len(given), len(given))
        var at = Int(made.unsafe_ptr())
        self.floats.append(made^)
        return Words(at, count)

    def put_ints(mut self, values: List[Int]) raises -> Words:
        var given = List[Int32](capacity=len(values) + 1)
        for k in range(len(values)):  # admission: the call's ints
            given.append(Int32(values[k]))
        if len(given) == 0:
            given.append(Int32(0))
        var made = transfer_upload_list[DType.int32](self.ctx, given, len(given), len(given))
        var at = Int(made.unsafe_ptr())
        self.ints.append(made^)
        self.sent.append(given^)
        return Words(at, len(values))

    def lend(mut self, address: Int, count: Int, there: Bool) raises -> Words:
        if there or count < 1:
            return Words(address, count)
        var made = self.rent(count)
        var view = device_view[DType.float32](self.ctx, made.at, count)
        self.ctx.enqueue_copy(dst_buf=view, src_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=address))
        _ = view^  # (a view: the words are `floats`')
        return made

    def answer(mut self, address: Int, count: Int, there: Bool) raises -> Words:
        if there or count < 1:
            return Words(address, count)
        return self.rent(count)

    def land(mut self, words: Words, address: Int, there: Bool) raises:
        if words.count < 1:
            return
        if there:
            publish_words(self.ctx, address, words.count // 2 if words.wide else words.count, MEMBER_F64 if words.wide else MEMBER_F32)
            return
        var view = device_view[DType.float32](self.ctx, words.at, words.count)
        self.ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=address), src_buf=view)
        _ = view^

    def home_ints(mut self, words: Words) raises -> Int:
        if len(self.home) < words.count:
            self.home.resize(words.count, Int32(0))
        var view = device_view[DType.int32](self.ctx, words.at, words.count)
        var at = Int(self.home.unsafe_ptr())
        transfer_download_i32_into[_INT_POOL](self.ctx, view, words.count, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at))
        _ = view^
        return at

    def _words[W: DType](self, w: Words, place: Int) -> WPtr[W]:
        """One array of a launch, whose words `floats` or the caller holds until `finish`: no view is made of it a launch. One the launch does
        not have is a word of its own, never read."""
        return WPtr[W](unsafe_from_address=w.at if w.at != 0 else self.spare + 8 * place)

    def _ints(self, w: Words, place: Int) -> IPtr:
        return IPtr(unsafe_from_address=w.at if w.at != 0 else self.spare + 8 * place)

    def cells[F: CdeCell](mut self, count: Int, first: Int, k: Int, args: CdeArgs, work: Int) raises:
        self.word_cells[Singles[F]](count, first, k, args, work)

    def word_cells[F: WordCell](mut self, count: Int, first: Int, k: Int, args: CdeArgs, work: Int) raises:
        if count < 1:
            return
        self.ctx.enqueue_function[cde_cell_kernel[F]](
            self._words[F.W](args.a, 0), self._words[F.W](args.b, 1), self._words[F.W](args.c, 2), self._words[F.W](args.d, 3),
            self._words[F.W](args.e, 4), self._words[F.W](args.f, 5), self._words[F.W](args.g, 6), self._words[F.W](args.h, 7),
            self._ints(args.p, 8), self._ints(args.q, 9),
            Int64(first), Int64(count), Int64(k), grid_dim=(ceildiv(count, _TPB), 1, 1), block_dim=(_TPB, 1, 1))

    def finish(mut self) raises:
        self.ctx.synchronize()
        self.floats.clear()
        self.ints.clear()
        self.sent.clear()
