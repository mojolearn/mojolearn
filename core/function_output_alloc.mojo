# SPDX-License-Identifier: Apache-2.0
"""THE OUTPUT ALLOCATOR OF THE GENERIC FUNCTION CALL (lane P3-F4 FN-SIGNAL, 2026-12-06; SHARED NEED X2 of
~/mojolearn-evidence/briefs-20261206/p3-f4-RESULT.md). Python-free; imports nothing of the package.

WHY. Many public functions return arrays whose shape only their entry knows, after it has read the call's values
and its inputs' shapes: `image.resize` (the `output_shape` value), `signal.upfirdn` (up, down and the filter's
length), `signal.butter` (the order and the output form), `medimg.label` (any rank), `signal.wavedec` (the level).
The call's own size rules (core/function_call.mojo: a symbol of the inputs, `n * m // d + a`, a param's int) cannot
say them, and a second "size" call would plan every such call twice. So the ENTRY allocates such an output itself,
at the moment it knows the shape, through the ALLOCATOR the call lends it:

  - the function's layout names an address slot `allocator_slot` (schema key "allocator": {"address": k}); the call
    writes there the address of a `FunctionAllocator` on its frame: the C function `function_output_alloc` and the
    call's `FunctionOutputSink`;
  - each output of the schema marked "sized" is one buffer of the sink, in the order of the sized outputs (`which`
    0, 1, ...), in the output's dtype; the entry asks for it with `fn_output_alloc(allocator, which, shape)` (rank
    0 .. 8, the extents) and writes it, row-major;
  - after the entry returns, the call MOVES every allocated buffer into the RESULT with the rank and extents the
    entry gave (no copy); an output the entry did not allocate is absent from this call (a tuple member Python
    returns only for some values: lfilter's zf without zi).

The Python doors (bindings/*_door.mojo) can reach the same entries in the Python pass with an allocator of their
own (one that makes the new `mojolearn.Array`), so the entry body is one for C and Python.

STATE: none kept between calls. The sink lives on the calling frame for one call; two libraries in one process
each pass their own. Cost: one allocation per sized output per call (the Python door allocates the same arrays);
nothing per element."""

#: (sink, which, rank, shape address) -> the data address, 0 when refused (a bad index, a second allocation of one
#: output, a rank outside 0 .. 8, a negative extent, an element count past FUNCTION_OUTPUT_MAX_BYTES). A C ABI
#: function never raises: `fn_output_alloc` turns 0 into words.
comptime FunctionOutputAllocFn = def(Int, Int, Int, Int) thin abi("C") -> Int
#: The largest rank of a sized output (core/function_call.mojo FUNCTION_RANK_MAX).
comptime FUNCTION_OUTPUT_RANK_MAX = 8
#: The largest byte count of one sized output (2^47: past any memory a call can hold).
comptime FUNCTION_OUTPUT_MAX_BYTES = 140737488355328

#: The MEMBER dtype codes a sized output takes (core/member_abi.mojo MEMBER_F32 .. MEMBER_I64, restated so this light
#: file imports no member ABI file).
comptime _F32 = 0
comptime _F64 = 1
comptime _I32 = 2
comptime _I64 = 3


@always_inline
def function_output_item_bytes(dtype: Int) -> Int:
    """The bytes of one element of a sized output's dtype (0: not a dtype a sized output takes)."""
    if dtype == _F32 or dtype == _I32:
        return 4
    if dtype == _F64 or dtype == _I64:
        return 8
    return 0


struct FunctionOutputSink(Movable):
    """The buffers of one call's sized outputs, in the schema's order of its sized outputs. `ranks[k]` -1: output k
    was not allocated in this call (absent). Sized once at creation and never grown, so a buffer's storage never
    moves while the entry writes it."""
    var dtypes: List[Int]
    var buffers: List[List[UInt8]]
    var ranks: List[Int]
    var shapes: List[List[Int]]

    def __init__(out self, var dtypes: List[Int]):
        var n = len(dtypes)
        self.dtypes = dtypes^
        self.buffers = List[List[UInt8]](capacity=n)
        self.ranks = List[Int](length=n, fill=-1)
        self.shapes = List[List[Int]](capacity=n)
        for _ in range(n):  # small-loop(the function's sized outputs, once per call)
            self.buffers.append(List[UInt8]())
            self.shapes.append(List[Int]())

    def count(self) -> Int:
        return len(self.dtypes)


struct FunctionAllocator(ImplicitlyCopyable, Movable):
    """What the request's allocator address points at: the allocating function and the call's sink (an address on
    the calling frame, alive for the call)."""
    var alloc: FunctionOutputAllocFn
    var sink: Int

    def __init__(out self, alloc: FunctionOutputAllocFn, sink: Int):
        self.alloc = alloc
        self.sink = sink


def function_output_alloc(sink: Int, which: Int, rank: Int, shape: Int) abi("C") -> Int:
    """Allocate sized output `which` of the sink at `sink` with `rank` extents read from `shape` (int64 words): the
    buffer's address, or 0 (refused: see FunctionOutputAllocFn). The buffer is not cleared: the entry writes every
    element (an entry that leaves some unwritten clears them itself, as the Python door's zeros do)."""
    if sink == 0 or rank < 0 or rank > FUNCTION_OUTPUT_RANK_MAX or (rank > 0 and shape == 0):
        return 0
    var s = MutPointer[FunctionOutputSink, MutUntrackedOrigin](unsafe_from_address=sink)
    if which < 0 or which >= s[].count() or s[].ranks[which] >= 0:
        return 0
    var item = function_output_item_bytes(s[].dtypes[which])
    if item == 0:
        return 0
    var extents = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=shape)
    var dims = List[Int](capacity=rank)
    var count = 1
    for a in range(rank):  # small-loop(the output's axes: at most 8)
        var n = Int(extents[a])
        if n < 0:
            return 0
        if n > 0 and count > FUNCTION_OUTPUT_MAX_BYTES // (n * item):
            return 0
        count *= n
        dims.append(n)
    s[].buffers[which] = List[UInt8](unsafe_uninit_length=max(count * item, 8))
    s[].ranks[which] = rank
    s[].shapes[which] = dims^
    return Int(s[].buffers[which].unsafe_ptr())


def fn_output_alloc(allocator: Int, which: Int, shape: List[Int]) raises -> Int:
    """THE ENTRY'S SIDE: sized output `which` of shape `shape` (rank len(shape), row-major), allocated by the call's
    allocator at address `allocator` (the request's allocator slot). Refused in words, never a silent 0."""
    if allocator == 0:
        raise Error("RuntimeError: mojolearn core: this call lends no output allocator (its schema row names no"
            + " \"allocator\"; core/function_output_alloc.mojo)")
    var lent = MutPointer[FunctionAllocator, MutUntrackedOrigin](unsafe_from_address=allocator)
    var words = List[Int64](capacity=max(len(shape), 1))
    for a in range(len(shape)):  # small-loop(the output's axes: at most 8)
        words.append(Int64(shape[a]))
    if len(words) == 0:
        words.append(Int64(1))
    var address = lent[].alloc(lent[].sink, which, len(shape), Int(words.unsafe_ptr()))
    _ = len(words)  # read through its address above
    if address == 0:
        var text = String("(")
        for a in range(len(shape)):  # small-loop(the output's axes, refusal only)
            text += (", " if a > 0 else "") + String(shape[a])
        raise Error("MemoryError: mojolearn core: output " + String(which) + " of shape " + text
            + ") could not be allocated (a negative extent, too many elements, or allocated twice)")
    return address
