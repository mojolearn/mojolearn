# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FOREIGN FRAMEWORK'S WRITER, for the verify tests of a Program's run on device arrays (lane w1043;
docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, "EXACTLY WHAT L5 ADDS FOR THE DEVICE RUN" (e), (f1), (f3)). A
caller such as PyTorch writes a run's inputs with kernels on a stream of ITS OWN and hands the stream's handle to the run.
Here the verify is that caller: it makes a second stream through the GPU driver's own C functions (a CUstream, or a
hipStream_t), queues a delay and then the kernel that writes the words, synchronizes nothing, and hands the handle on.

THE DELAY makes the fault arm deterministic, never flaky: one thread runs a chain of LATE_ROUNDS integer steps, each
reading the one before (some tenths of a second on either vendor), so a run that does not wait for the stream reads the
vector's zeros, while a run that waits reads the words however long the delay is. The bound is a constant.

THE EVENT, recorded behind the write on the same stream, says whether the writer has finished (`late_done`): a run that was
refused must have waited for it, because its queue held a copy of the words. The library's own event is recorded later
on the same stream, so a queue that has drained is always past this one.

Reached through sequence/verify_lend_run.mojo `verify_lend` only, under its device-work hold, in CUDA and ROCm libraries
(the evidence unit, never a product unit). The driver library is the one the process already runs on: never a second
copy. Once per test that asks for it."""
from std.ffi import OwnedDLHandle
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceStream
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_route import VENDOR_CUDA
from core.member_route_rule import MEMBER_ROUTE_VENDOR
from core.session_context import sequence_ctx
from core.shared_slot import SharedSlot
from sequence.seq_tensor import seq_tensor_alloc, seq_tensor_free, seq_tensor_ptr, seq_tensor_upload

#: the delay's steps
comptime LATE_ROUNDS = 1 << 25
comptime _TPB = 256
comptime _CUDA = MEMBER_ROUTE_VENDOR == VENDOR_CUDA
#: the driver's C functions: (out stream, flags), (stream), (out event, flags), (event, stream), (event), (event)
comptime _STREAM_NEW = "cuStreamCreate" if _CUDA else "hipStreamCreateWithFlags"
comptime _STREAM_FREE = "cuStreamDestroy_v2" if _CUDA else "hipStreamDestroy"
comptime _EVENT_NEW = "cuEventCreate" if _CUDA else "hipEventCreateWithFlags"
comptime _EVENT_RECORD = "cuEventRecord" if _CUDA else "hipEventRecord"
comptime _EVENT_QUERY = "cuEventQuery" if _CUDA else "hipEventQuery"
comptime _EVENT_FREE = "cuEventDestroy_v2" if _CUDA else "hipEventDestroy"
#: CU_STREAM_NON_BLOCKING, hipStreamNonBlocking: no implicit order with the driver's default stream, so that nothing but the
#: run's own wait orders the read behind the write
comptime _NON_BLOCKING = 1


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


def _device_words(handle: Int, n: Int) raises -> MutPointer[Float32, MutAnyOrigin]:
    """The device address of resident tensor `handle` as a kernel takes it."""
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
    raise Error("RuntimeError: a verify test makes a stream of its own, and this process has loaded no GPU driver library "
        + "named " + names[0])


def _served(code: Int32, what: StaticString) raises:
    if code != 0:
        raise Error("RuntimeError: a verify test's own stream: " + String(what) + " answered " + String(Int(code)))


struct _LateWriter(Movable):
    """One writer and what it reads, alive until its stream has run: `raw` the driver's stream and event."""
    var words: Int
    var staged: Int
    var delay: Int
    var driver: OwnedDLHandle
    var raw: List[Int]
    var stream: Optional[DeviceStream]

    def __init__(out self, words: Int, var driver: OwnedDLHandle):
        self.words = words
        self.staged = 0
        self.delay = 0
        self.driver = driver^
        self.raw = List[Int](length=2, fill=0)
        self.stream = Optional[DeviceStream](None)

    def end(mut self) raises:
        """Everything the writer holds given back, after its stream has run."""
        var ctx = sequence_ctx()
        if self.stream:
            self.stream.value().synchronize()
            self.stream = Optional[DeviceStream](None)
        with ctx.push_context():
            if self.raw[1] != 0:
                _served(self.driver.get_function[Int32](_EVENT_FREE)(self.raw[1]), _EVENT_FREE)
                self.raw[1] = 0
            if self.raw[0] != 0:
                _served(self.driver.get_function[Int32](_STREAM_FREE)(self.raw[0]), _STREAM_FREE)
                self.raw[0] = 0
        if self.staged != 0:
            _ = seq_tensor_free(self.staged)
            self.staged = 0
        if self.delay != 0:
            _ = seq_tensor_free(self.delay)
            self.delay = 0

    def begin(mut self, n: Int, source: Int) raises:
        """The stream made, the delay and the write queued on it, the event behind them. Nothing is waited for."""
        var ctx = sequence_ctx()
        self.staged = seq_tensor_alloc(n, False)
        _ = seq_tensor_upload(self.staged, source, n)
        self.delay = seq_tensor_alloc(1, True)
        # both kernels are compiled before the delay is queued, so no compile is spent out of it
        var wait = ctx.compile_function[_delay_kernel]()
        var write = ctx.compile_function[_words_kernel]()
        ctx.synchronize()  # the vector's zeros are in place before the stream starts
        with ctx.push_context():
            var made = Int(self.raw.unsafe_ptr())
            _served(self.driver.get_function[Int32](_STREAM_NEW)(made, UInt32(_NON_BLOCKING)), _STREAM_NEW)
            _served(self.driver.get_function[Int32](_EVENT_NEW)(made + 8, UInt32(0)), _EVENT_NEW)
        _ = len(self.raw)  # written through its address above
        # (the form autograd/program_device_execution.mojo wraps a caller's stream in)
        var stream = ctx.create_external_stream(
            Optional(MutPointer[NoneType, MutAnyOrigin](unsafe_from_address=self.raw[0])))
        stream.enqueue_function(wait, _device_words(self.delay, 1), Int64(LATE_ROUNDS),
                                grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
        stream.enqueue_function(write, _device_words(self.words, n), _device_words(self.staged, n), Int64(n),
                                grid_dim=((n + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
        self.stream = Optional(stream^)
        with ctx.push_context():
            _served(self.driver.get_function[Int32](_EVENT_RECORD)(self.raw[1], self.raw[0]), _EVENT_RECORD)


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
    var writer = _LateWriter(words, _driver())
    try:
        writer.begin(n, source)
    except error:
        try:
            writer.end()
        except:
            pass  # the refusal below is the one the test reports
        raise error^
    var stream = writer.raw[0]
    _WRITERS.get_or_create_ptr()[].held.append(writer^)
    return stream


def late_done(words: Int) raises -> Bool:
    """Whether the writer of tensor `words` has finished; True for a tensor no late writer writes."""
    var slot = _WRITERS.get_or_create_ptr()
    for k in range(len(slot[].held)):  # small-loop(the writers held: one)
        if slot[].held[k].words == words:
            var code = Int32(0)
            with sequence_ctx().push_context():
                code = slot[].held[k].driver.get_function[Int32](_EVENT_QUERY)(slot[].held[k].raw[1])
            return code == 0
    return True


def late_end(words: Int) raises:
    """The writer of tensor `words` given back after its stream has run; nothing for a tensor no late writer writes."""
    var slot = _WRITERS.get_or_create_ptr()
    for k in range(len(slot[].held)):  # small-loop(the writers held: one)
        if slot[].held[k].words == words:
            var writer = slot[].held.pop(k)
            writer.end()
            return
