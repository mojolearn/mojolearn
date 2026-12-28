# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FOREIGN FRAMEWORK'S WRITER, for the verify tests of a Program's run on device arrays (lane w1043;
docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, "EXACTLY WHAT L5 ADDS FOR THE DEVICE RUN" (e), (f1), (f3)). A
caller such as PyTorch writes a run's inputs with kernels on a stream of ITS OWN and hands the stream's handle to the run.
Here the verify is that caller: it makes a second stream through the GPU driver's own C functions (a CUstream, or a
hipStream_t), queues a delay and then the kernel that writes the words, synchronizes nothing, and hands the handle on.

WHAT IS JUDGED depends on no speed (audit w1043a): a run that waits for the stream reads the words however long or short
the delay is, so a right library is never refused for its timing; and `late_done`, asked when the run has returned, says
whether the run came back before the write it had to wait for.

WHAT THE DELAY IS FOR is the other side, that a run which does NOT wait is seen. It is a time, not a count of steps:
`_rounds` times the chain on the GPU at hand and queues as many steps as last LATE_NS there, so a faster GPU gets a
longer chain. A run that does not wait would be missed only if the host took LATE_NS from the end of `begin` to the run's
first queued copy (one allocation and one enqueue; nothing on that way waits for the device).

A SHARED HARDWARE QUEUE. ROCm lays its streams on a few hardware queues; on one queue with the library's own stream the order
holds whether the run waits or not. So `begin` looks: with the writer queued, one launch of the library's own stream is
waited for; the writer still running then means that the two streams are independent. Else the words are zeroed and
another stream is made (the earlier ones kept, so the driver goes on to its next queue), at most _STREAMS of them. Where
all share one queue the test still judges the run's answer, and a run that does not wait gives the right one there.

THE EVENT, recorded behind the write on the same stream, says whether the writer has finished (`late_done`). The library's own
event is recorded later on the same stream, so a run that has waited is always past this one.

THE DRIVER'S FUNCTIONS are looked up in the driver library the process already runs on (never a second copy), all six
before anything is made: a process without it, or a driver without one of them, is refused in words naming it, and the
test's outcome is REFUSED, the verify's word for a test that could not run: never a crash and never a pass.

Reached through sequence/verify_lend_run.mojo `verify_lend` only, under its device-work hold, in CUDA and ROCm libraries
(the evidence unit, never a product unit). Once per test that asks for it."""
from std.ffi import OwnedDLHandle
from std.time import perf_counter_ns
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceStream
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.column_forward import column_call2
from core.device_route import VENDOR_CUDA
from core.member_route_rule import MEMBER_ROUTE_VENDOR
from core.session_context import sequence_ctx
from core.shared_slot import SharedSlot
from sequence.seq_tensor import seq_tensor_alloc, seq_tensor_free, seq_tensor_ptr, seq_tensor_upload

#: how long the writer's delay lasts at least, in nanoseconds of this GPU's own time (module note)
comptime LATE_NS = 400_000_000
#: the streams tried for one that is independent of the library's: ROCm's default is four hardware queues
comptime _STREAMS = 4
comptime _TPB = 256
comptime _CUDA = MEMBER_ROUTE_VENDOR == VENDOR_CUDA
#: the driver's C functions, by their place in `_LateWriter.entries` (`_entry_names`): (out stream, flags), (stream),
#: (out event, flags), (event, stream), (event), (event)
comptime _STREAM_NEW = 0
comptime _STREAM_FREE = 1
comptime _EVENT_NEW = 2
comptime _EVENT_RECORD = 3
comptime _EVENT_QUERY = 4
comptime _EVENT_FREE = 5
#: CU_STREAM_NON_BLOCKING, hipStreamNonBlocking: no implicit order with the driver's default stream, so that nothing but the
#: run's own wait orders the read behind the write
comptime _NON_BLOCKING = 1
#: CUDA_ERROR_NOT_READY, hipErrorNotReady: a queried event that has not been reached
comptime _NOT_READY = 600


def _words_kernel(dst: MutPointer[Float32, MutAnyOrigin], src: MutPointer[Float32, MutAnyOrigin], count: Int64):
    """dst[i] = src[i], one word a thread."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        dst.unsafe_store(i, src.unsafe_load(i))


def _delay_kernel(word: MutPointer[Float32, MutAnyOrigin], rounds: Int64):
    """`rounds` steps of one integer chain on one thread; its last value is stored, so none of it can be dropped."""
    var x = UInt32(2463534242)
    for _ in range(Int(rounds)):
        x = (x ^ (x >> 15)) * UInt32(739982445)
    word.unsafe_store(0, Float32(x & UInt32(65535)))


@always_inline
def _device_words(handle: Int, n: Int) raises -> MutPointer[Float32, MutAnyOrigin]:
    """The device address of resident tensor `handle` as a kernel takes it: the one place a launch of this file takes a
    pointer. The tensor lives until `seq_tensor_free`, which every caller does after its stream has run."""
    return seq_tensor_ptr(handle, n, "a verify array").unsafe_origin_cast[MutAnyOrigin]()


def own_stream_write(words: Int, n: Int, source: Int) raises:
    """The n floats at host address `source` written into resident tensor `words` by a kernel on the library's own stream,
    which is then synchronized: the caller that waits for its writes itself and gives the run no stream."""
    var ctx = sequence_ctx()
    var staged = seq_tensor_alloc(n, False)
    try:
        _ = seq_tensor_upload(staged, source, n)
        ctx.enqueue_function[_words_kernel](
            _device_words(words, n), _device_words(staged, n), Int64(n),
            grid_dim=((n + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
        ctx.synchronize()
    except error:
        _ = seq_tensor_free(staged)
        raise error^
    _ = seq_tensor_free(staged)


def _driver() raises -> OwnedDLHandle:
    """The GPU driver library this process already loaded."""
    var names: List[String]
    comptime if _CUDA:
        names = ["libcuda.so.1", "libcuda.so"]
    else:
        names = ["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"]
    for k in range(len(names)):  # small-loop(the driver's names: two or three)
        try:
            return OwnedDLHandle(names[k], flags=2 | 4)  # RTLD_NOW | RTLD_NOLOAD
        except:
            pass  # (not loaded under this name)
    raise Error("RuntimeError: this test cannot run here: it makes a stream of its own, and this process has loaded no GPU "
        + "driver library named " + names[0])


def _entry_names() -> List[String]:
    """The driver's six functions by their exported names, in the order of _STREAM_NEW .. _EVENT_FREE."""
    var names: List[String]
    comptime if _CUDA:
        names = ["cuStreamCreate", "cuStreamDestroy_v2", "cuEventCreate", "cuEventRecord", "cuEventQuery",
                 "cuEventDestroy_v2"]
    else:
        names = ["hipStreamCreateWithFlags", "hipStreamDestroy", "hipEventCreateWithFlags", "hipEventRecord",
                 "hipEventQuery", "hipEventDestroy"]
    return names^


def _driver_entries(driver: OwnedDLHandle) raises -> List[Int]:
    """The addresses of `_entry_names` in `driver`; one it does not export is refused in words naming it."""
    var names = _entry_names()
    var entries = List[Int](capacity=len(names))
    for k in range(len(names)):  # small-loop(the driver's six functions)
        var found = driver.get_symbol[UInt8](names[k])
        if not found:
            raise Error("RuntimeError: this test cannot run here: it makes a stream of its own, and this machine's GPU driver "
                + "library exports no " + names[k])
        entries.append(Int(found.value()))
    return entries^


struct _LateWriter(Movable):
    """One writer and what it reads, alive until its streams have run. `raw`: a driver stream and its event for each
    stream made, the last pair the writer's."""
    var words: Int
    var staged: Int
    var delay: Int
    var probe: Int
    var driver: OwnedDLHandle
    var entries: List[Int]
    var raw: List[Int]
    var streams: List[DeviceStream]

    def __init__(out self, words: Int, var driver: OwnedDLHandle, var entries: List[Int]):
        self.words = words
        self.staged = 0
        self.delay = 0
        self.probe = 0
        self.driver = driver^
        self.entries = entries^
        self.raw = List[Int]()
        self.streams = List[DeviceStream]()

    def _ask(self, which: Int, a0: Int, a1: Int) -> Int:
        """Driver function `which` called; its status (a C int: the low 32 bits). A function of one argument reads the
        first alone, as every C function called with a word more does on these machines."""
        return column_call2(self.entries[which], a0, a1) & 0xFFFFFFFF

    def _served(self, which: Int, a0: Int, a1: Int) raises:
        """`_ask`, any status but 0 refused in words naming the function."""
        var status = self._ask(which, a0, a1)
        if status != 0:
            raise Error("RuntimeError: a verify test's own stream: " + _entry_names()[which] + " answered " + String(status))

    def _made(self, which: Int, flags: Int) raises -> Int:
        """The handle the driver's function `which` (_STREAM_NEW, _EVENT_NEW) makes."""
        var made = List[Int](length=1, fill=0)
        self._served(which, Int(made.unsafe_ptr()), flags)
        return made[0]

    def done(self) raises -> Bool:
        """Whether the writer has finished: the event behind its write is reached."""
        var status = 0
        with sequence_ctx().push_context():
            status = self._ask(_EVENT_QUERY, self.raw[len(self.raw) - 1], 0)
        if status != 0 and status != _NOT_READY:
            raise Error("RuntimeError: a verify test's own stream: " + _entry_names()[_EVENT_QUERY] + " answered "
                + String(status))
        return status == 0

    def end(mut self) raises:
        """Everything the writer holds given back, after its streams have run."""
        for k in range(len(self.streams)):  # small-loop(the streams made: one, at most _STREAMS)
            self.streams[k].synchronize()
        self.streams.clear()
        with sequence_ctx().push_context():
            while len(self.raw) > 0:  # small-loop(the same streams: an event, then its stream)
                var made = self.raw.pop()
                if made != 0:
                    self._served(_EVENT_FREE if len(self.raw) % 2 == 1 else _STREAM_FREE, made, 0)
        for tensor in [self.staged, self.delay, self.probe]:  # small-loop(three tensors)
            if tensor != 0:
                _ = seq_tensor_free(tensor)
        self.staged = 0
        self.delay = 0
        self.probe = 0

    def _rounds(self) raises -> Int64:
        """The steps of the delay's chain that last LATE_NS on this GPU: timed on the library's own stream, four times as
        many until the time is long enough to divide by (about 0.1 s in all, once per test that asks for a writer)."""
        var ctx = sequence_ctx()
        var rounds = 1 << 16
        var ns = 1
        while ns < LATE_NS // 16 and rounds < 1 << 38:  # small-loop(at most eleven timings)
            rounds *= 4
            ctx.synchronize()
            var start = Int(perf_counter_ns())
            ctx.enqueue_function[_delay_kernel](
                _device_words(self.delay, 1), Int64(rounds), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
            ctx.synchronize()
            ns = max(Int(perf_counter_ns()) - start, 1)
        return Int64(rounds * (LATE_NS // ns + 1))

    def begin(mut self, n: Int, source: Int) raises:
        """The stream made, the delay and the write queued on it, the event behind them. The write is not waited for."""
        var ctx = sequence_ctx()
        self.staged = seq_tensor_alloc(n, False)
        _ = seq_tensor_upload(self.staged, source, n)
        self.delay = seq_tensor_alloc(1, True)
        self.probe = seq_tensor_alloc(1, True)
        # both kernels are compiled before the delay is queued, so no compile is spent out of it
        var wait = ctx.compile_function[_delay_kernel]()
        var write = ctx.compile_function[_words_kernel]()
        var rounds = self._rounds()
        var zeros = List[Float32](length=n, fill=Float32(0.0))
        for _ in range(_STREAMS):  # small-loop(the streams tried: one where streams are independent)
            # the vector's zeros are in place before the writer starts (an upload waits for its copy)
            _ = seq_tensor_upload(self.words, Int(zeros.unsafe_ptr()), n)
            var at = len(self.raw)
            with ctx.push_context():
                var made = self._made(_STREAM_NEW, _NON_BLOCKING)
                self.raw.append(made)
                self.raw.append(0)  # (the pair is whole before the event is made: `end` reads pairs)
                made = self._made(_EVENT_NEW, 0)
                self.raw[at + 1] = made
            # (the form autograd/program_device_execution.mojo wraps a caller's stream in; held before anything is queued
            # on it, so `end` waits for the stream on every path)
            self.streams.append(ctx.create_external_stream(
                Optional(MutPointer[NoneType, MutAnyOrigin](unsafe_from_address=self.raw[at]))))
            var k = len(self.streams) - 1
            # COMPILE RISK (never compiled): `DeviceStream.enqueue_function(f, *args, grid_dim=, block_dim=)` as Modular's
            # public page of DeviceStream gives it; the tree has no other launch on a stream
            self.streams[k].enqueue_function(wait, _device_words(self.delay, 1), rounds,
                                             grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
            self.streams[k].enqueue_function(write, _device_words(self.words, n), _device_words(self.staged, n), Int64(n),
                                             grid_dim=((n + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
            with ctx.push_context():
                self._served(_EVENT_RECORD, self.raw[at + 1], self.raw[at])
            # A SHARED HARDWARE QUEUE (module note): one launch of the library's own stream, waited for
            ctx.enqueue_function[_delay_kernel](
                _device_words(self.probe, 1), Int64(1), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
            ctx.synchronize()
            if not self.done():
                break
        _ = len(zeros)  # read through its address above


struct _LateWriters(Defaultable, Movable):
    """The writers whose tensors are still lent (one, or none). Read and written under the device-work hold only."""
    var held: List[_LateWriter]

    def __init__(out self):
        self.held = List[_LateWriter]()


comptime _NAME = "MojolearnVerifyLateWritersIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnVerifyLateWritersFastV1"
comptime _WRITERS = SharedSlot[_LateWriters, _NAME, 1]


def late_write(words: Int, n: Int, source: Int) raises -> Int:
    """The n floats at host address `source` queued to be written into resident tensor `words` on a second stream, behind the
    delay; answers the stream's handle. `late_end` gives it all back before the tensor is freed."""
    var driver = _driver()
    var entries = _driver_entries(driver)
    var writer = _LateWriter(words, driver^, entries^)
    try:
        writer.begin(n, source)
    except error:
        try:
            writer.end()
        except:
            pass  # the refusal below is the one the test reports
        raise error^
    var stream = writer.raw[len(writer.raw) - 2]
    _WRITERS.get_or_create_ptr()[].held.append(writer^)
    return stream


def late_done(words: Int) raises -> Bool:
    """Whether the writer of tensor `words` has finished; True for a tensor no late writer writes."""
    var slot = _WRITERS.get_or_create_ptr()
    for k in range(len(slot[].held)):  # small-loop(the writers held: one)
        if slot[].held[k].words == words:
            return slot[].held[k].done()
    return True


def late_end(words: Int) raises:
    """The writer of tensor `words` given back after its stream has run; nothing for a tensor no late writer writes."""
    var slot = _WRITERS.get_or_create_ptr()
    for k in range(len(slot[].held)):  # small-loop(the writers held: one)
        if slot[].held[k].words == words:
            var writer = slot[].held.pop(k)
            writer.end()
            return
