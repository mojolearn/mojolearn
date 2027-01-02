# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RUNNER OF A STORED PROGRAM (lane w1474, 2027-01-02; docs/plans/PROGRAMS_AS_DATA.md section 9, lane 0): a library function whose body is a
program hands a call here (core/composed_ask.mojo), and the one evaluator's cells (usermodel/eval.mojo `um_binary`, `um_unary`) treat each
element of its arrays by the program's steps. Compiled ONCE, in the unit `composed`: one kernel a word and one host loop a word, whatever
the program is. So what is verified of these bytes is verified of every function that runs through them.

THE ORDER OF AN ELEMENT'S STEPS is the text's own, every operation rounded by itself, and nothing passes between two elements: the answer does
not depend on the column, on the number of threads or on how many elements stand in a block.

ON THE DEVICE a thread takes an element after another, grid-stride; its values stand in its own words (at most COMPOSED_REGISTERS). Every
thread is at the same step at one time, so the choice of the operation is the same branch for all of them. ON THE HOST a task takes
BLOCK elements at a time and chooses the operation before the loop over them (`_block_step`).

RESIDENCY (core/composed_ask.mojo) is decided here and nowhere else: a lent array is a view, an answer that stays is written where it
stands, a host array has one upload and a host answer one download, and the call waits once. The program's steps and constants go to a device
once a process, at the first call there (`_there`; no report of the session's copies counts them). What the call is told in numbers goes with
the launch.

COST, a call, over a kernel of the function's own: the one probe of the process's table that gives the caller its program's pointer, an acquire
load that says the program is made and, on a device, one that says its copy is there, the short lists of the call's arrays and answers, and the seam's
call. No text is read and no lock is taken after the first call. In the loop, a step reads four whole numbers. A kernel that holds its formula at compile time reads none: a function with a recorded win over this keeps its kernel, as an
operation a program calls (AGENTS.md "Algorithms are composable programs wherever they can be").

STATE: none of the module; the program belongs to its function's slot. UNSAFE MEMORY OPERATIONS: the call's addresses made pointers and
views, once an array; the program's lock words read by their address, as every slot's are."""
from std.atomic import Atomic, Ordering
from core.composed_ask import (
    COMPOSED_ANSWERS, COMPOSED_ARRAYS, COMPOSED_AXES, COMPOSED_DEVICES, COMPOSED_DEVICE_WORD, COMPOSED_NUMBERS, COMPOSED_REGISTERS,
    COMPOSED_STEP_WORDS, ComposedAsk, HeldPointer, HeldProgram,
)
from core.d64_words import dw
from core.device_lent import answer_land, answer_words, lent_words
from core.device_work_lock import DEVICE_WORK_DEVICES
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.neural_context import process_ctx
from core.session_queue import SPECIAL_TABLES_CTX_SLOT, on_session_queue
from core.shared_slot import shared_slot_publish, shared_slot_published, shared_slot_unlock, shared_slot_wait_lock
from core.width_words import unum
from composed.text import composed_make
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from usermodel.eval import um_binary, um_unary
from usermodel.words import UO_LAST, um_is_binary, um_is_unary

comptime _TPB = 128
comptime _MAX_BLOCKS = 65535
#: the elements a host task treats together: enough that the choice of an operation is paid for few of them, few enough that a program's
#: values stay in the nearest memory (32 registers of 64 float64 numbers are 16 KiB)
comptime BLOCK = 64
#: about the scalar operations of one step, for the host's tasks
comptime _WORK = 8
#: an answer's axes and extents, then each array's strides
comptime _LAYOUT = 1 + COMPOSED_AXES + COMPOSED_ARRAYS * COMPOSED_AXES

comptime _Words[W: DType] = MutPointer[Scalar[W], MutAnyOrigin]
comptime _Steps = MutPointer[Int32, MutAnyOrigin]
comptime _Layout = MutPointer[Int64, MutAnyOrigin]


# ---------------------------------------------------------------- one step


@always_inline
def composed_value[W: DType](op: Int, x: Scalar[W], y: Scalar[W]) -> Scalar[W]:
    """One step's value: the evaluator's cell; `y` the second operand, or what an operation of one value takes beside it."""
    if um_is_binary(op):
        return um_binary(op, x, y)
    return um_unary(op, x, y)


@always_inline
def _spread_place(layout: _Layout, k: Int, i: Int) -> Int:
    """Where element i of the answer finds array k's (core/composed_ask.mojo ComposedArray.strides)."""
    var rest = i
    var at = 0
    var a = Int(layout[unsafe_offset=0]) - 1
    while a >= 0:  # small-loop(the answer's axes: at most 8)
        var extent = Int(layout[unsafe_offset=1 + a])
        var up = rest // extent
        at += (rest - up * extent) * Int(layout[unsafe_offset=1 + COMPOSED_AXES + k * COMPOSED_AXES + a])
        rest = up
        a -= 1
    return at


@always_inline
def _place(layout: _Layout, same: Int, spread: Int, k: Int, i: Int) -> Int:
    """Array k's element of the answer's element i. Bit k of `same`: the array has the answer's shape; of `spread`: it is repeated along some
    axes; of neither: it is one element."""
    if (same >> k) & 1 != 0:
        return i
    return _spread_place(layout, k, i) if (spread >> k) & 1 != 0 else 0


# ---------------------------------------------------------------- the device


@always_inline
def _operand_word[W: DType](values: Array[Scalar[W], COMPOSED_REGISTERS], constants: _Words[W], registers: Int, at: Int) -> Scalar[W]:
    if at < registers:
        return values[at]
    return constants[unsafe_offset=at - registers]


def k_composed[W: DType](steps: _Steps, constants: _Words[W], layout: _Layout, x0: _Words[W], x1: _Words[W], x2: _Words[W], x3: _Words[W],
                         x4: _Words[W], x5: _Words[W], y0: _Words[W], y1: _Words[W], y2: _Words[W], y3: _Words[W], y4: _Words[W], y5: _Words[W],
                         n: Int64, shape: Int64, n0: Scalar[W], n1: Scalar[W], n2: Scalar[W], n3: Scalar[W], n4: Scalar[W], n5: Scalar[W],
                         n6: Scalar[W], n7: Scalar[W]):
    """An element a thread, grid-stride. `steps`: the program's, then the registers of its arrays, then its answers' operands; `shape`:
    `_packed`."""
    comptime assert COMPOSED_ARRAYS == 6 and COMPOSED_ANSWERS == 6 and COMPOSED_NUMBERS == 8, "composed/run.mojo: the kernel's arguments"
    var said = Int(shape)
    var count = said & 0xFFFF
    var registers = (said >> 16) & 0xFF
    var arrays = (said >> 24) & 0xF
    var answers = (said >> 28) & 0xF
    var same = (said >> 32) & 0xFF
    var spread = (said >> 40) & 0xFF
    var ends = count * COMPOSED_STEP_WORDS
    var values = Array[Scalar[W], COMPOSED_REGISTERS](fill=unum[W, 0.0]())
    values[0] = n0  # (the call's numbers stand first; a register that no number has is written before it is read)
    values[1] = n1
    values[2] = n2
    values[3] = n3
    values[4] = n4
    values[5] = n5
    values[6] = n6
    values[7] = n7
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        values[Int(steps[unsafe_offset=ends])] = x0[unsafe_offset=_place(layout, same, spread, 0, i)]
        if arrays > 1:
            values[Int(steps[unsafe_offset=ends + 1])] = x1[unsafe_offset=_place(layout, same, spread, 1, i)]
        if arrays > 2:
            values[Int(steps[unsafe_offset=ends + 2])] = x2[unsafe_offset=_place(layout, same, spread, 2, i)]
        if arrays > 3:
            values[Int(steps[unsafe_offset=ends + 3])] = x3[unsafe_offset=_place(layout, same, spread, 3, i)]
        if arrays > 4:
            values[Int(steps[unsafe_offset=ends + 4])] = x4[unsafe_offset=_place(layout, same, spread, 4, i)]
        if arrays > 5:
            values[Int(steps[unsafe_offset=ends + 5])] = x5[unsafe_offset=_place(layout, same, spread, 5, i)]
        for s in range(count):  # the program's steps, in order (each reads what is before it)
            var w = s * COMPOSED_STEP_WORDS
            var a = _operand_word[W](values, constants, registers, Int(steps[unsafe_offset=w + 2]))
            var b = _operand_word[W](values, constants, registers, Int(steps[unsafe_offset=w + 3]))
            values[Int(steps[unsafe_offset=w + 1])] = composed_value[W](Int(steps[unsafe_offset=w]), a, b)
        var made = ends + arrays
        y0[unsafe_offset=i] = _operand_word[W](values, constants, registers, Int(steps[unsafe_offset=made]))
        if answers > 1:
            y1[unsafe_offset=i] = _operand_word[W](values, constants, registers, Int(steps[unsafe_offset=made + 1]))
        if answers > 2:
            y2[unsafe_offset=i] = _operand_word[W](values, constants, registers, Int(steps[unsafe_offset=made + 2]))
        if answers > 3:
            y3[unsafe_offset=i] = _operand_word[W](values, constants, registers, Int(steps[unsafe_offset=made + 3]))
        if answers > 4:
            y4[unsafe_offset=i] = _operand_word[W](values, constants, registers, Int(steps[unsafe_offset=made + 4]))
        if answers > 5:
            y5[unsafe_offset=i] = _operand_word[W](values, constants, registers, Int(steps[unsafe_offset=made + 5]))
        i += stride


def _packed(held: HeldProgram, same: Int, spread: Int) -> Int64:
    """`k_composed`'s `shape`: what it reads once a thread, in one argument."""
    return Int64(held.count() | (held.registers << 16) | (held.arrays << 24) | (len(held.answer_at) << 28) | (same << 32) | (spread << 40))


def _there(ctx: DeviceContext, mut held: HeldProgram) raises -> Int:
    """Which of the program's copies is `ctx`'s device's: one acquire load once it is there. The first call on a device sends it, under the
    program's lock."""
    comptime assert COMPOSED_DEVICES == DEVICE_WORK_DEVICES, "core/composed_ask.mojo: a word a device"
    var device = Int(ctx.id())
    if device < 0 or device >= COMPOSED_DEVICES:
        raise Error("ValueError: mojolearn: device " + String(device) + " is not one of the first " + String(COMPOSED_DEVICES)
                    + " of this machine, which are those the library uses; choose one of them")
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](held.lock.unsafe_ptr())
    var word = lock.unsafe_offset(COMPOSED_DEVICE_WORD + device)
    var kept = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    if kept != 0:
        return kept - 1
    shared_slot_wait_lock(lock)
    try:
        kept = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
        if kept == 0:
            _send(ctx, held)
            kept = len(held.there_steps)
            Atomic.store[ordering=Ordering.RELEASE](word, Int64(kept))
    finally:
        shared_slot_unlock(lock)
    return kept - 1


def _send(ctx: DeviceContext, mut held: HeldProgram) raises:
    """One more copy of the program's steps and constants, on `ctx`'s device; the copies wait once. Under the program's lock."""
    if len(held.there_steps) == 0:  # (room for every device at once: an append moves no copy that another device's call reads)
        held.there_steps.reserve(COMPOSED_DEVICES)
        held.there_wide.reserve(COMPOSED_DEVICES)
        held.there_narrow.reserve(COMPOSED_DEVICES)
    var said = held.steps.copy()
    said.extend(held.array_at.copy())
    said.extend(held.answer_at.copy())
    var steps = ctx.enqueue_create_buffer[DType.int32](len(said))
    var wide = ctx.enqueue_create_buffer[DType.uint64](max(len(held.wide), 1))
    var narrow = ctx.enqueue_create_buffer[DType.float32](max(len(held.narrow), 1))
    ctx.enqueue_copy(dst_buf=steps, src_ptr=said.unsafe_ptr())
    if len(held.wide) > 0:
        ctx.enqueue_copy(dst_buf=wide, src_ptr=held.wide.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=narrow, src_ptr=held.narrow.unsafe_ptr())
    ctx.synchronize()
    _ = len(said)  # (read by the copy until here)
    held.there_steps.append(steps^)
    held.there_wide.append(wide^)
    held.there_narrow.append(narrow^)


@always_inline
def _at[W: DType](held: List[DeviceBuffer[W]], k: Int) -> _Words[W]:
    """Buffer k's first word; the first buffer's where there is no such one (the kernel reads none of it)."""
    return held[k if k < len(held) else 0].unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def _layout_of(ask: ComposedAsk, mut same: Int, mut spread: Int) -> List[Int64]:
    """How the arrays lie in the answer: a bit an array (`_place`), and, where one is repeated along an axis, the words `_spread_place`
    reads (else one that nobody does)."""
    for k in range(len(ask.arrays)):  # small-loop(the call's arrays: at most 6)
        if len(ask.arrays[k].strides) > 0:
            spread |= 1 << k
        elif ask.arrays[k].count != 1:
            same |= 1 << k
    if spread == 0:
        return List[Int64](length=1, fill=Int64(0))
    var words = List[Int64](length=_LAYOUT, fill=Int64(0))
    words[0] = Int64(len(ask.shape))
    for a in range(len(ask.shape)):  # small-loop(the answer's axes: at most 8)
        words[1 + a] = Int64(ask.shape[a])
    for k in range(len(ask.arrays)):  # small-loop(as above)
        for a in range(len(ask.arrays[k].strides)):  # small-loop(as above)
            words[1 + COMPOSED_AXES + k * COMPOSED_AXES + a] = Int64(ask.arrays[k].strides[a])
    return words^


@always_inline
def _number[W: DType](ask: ComposedAsk, k: Int) -> Scalar[W]:
    """The call's number k in the call's word; 0 where the program takes fewer."""
    if k >= len(ask.numbers):
        return unum[W, 0.0]()
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dw(ask.numbers[k]))
    else:
        return rebind[Scalar[W]](Float32(ask.numbers[k]))


def _on_device[W: DType](mut held: HeldProgram, ask: ComposedAsk) raises:
    comptime assert on_session_queue(SPECIAL_TABLES_CTX_SLOT), "a lent array is read on the session's queue"
    var ctx = process_ctx[SPECIAL_TABLES_CTX_SLOT]()
    var mine = _there(ctx, held)
    var n = ask.elements
    var given = List[DeviceBuffer[W]]()
    for k in range(len(ask.arrays)):  # small-loop(the call's arrays)
        given.append(lent_words[W](ctx, ask.arrays[k].address, ask.arrays[k].count, ask.arrays[k].there))
    var made = List[DeviceBuffer[W]]()
    for k in range(len(ask.answers)):  # small-loop(the call's answers)
        made.append(answer_words[W](ctx, ask.answers[k], n, ask.there))
    var same = 0
    var spread = 0
    var layout = _layout_of(ask, same, spread)
    var steps = held.there_steps[mine].unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
    var lies = List[DeviceBuffer[DType.int64]]()
    var lie = steps.unsafe_bitcast[Int64]()  # (read by no thread where no array is repeated: nothing is made or sent for it)
    if spread != 0:
        lies.append(ctx.enqueue_create_buffer[DType.int64](len(layout)))
        ctx.enqueue_copy(dst_buf=lies[0], src_ptr=layout.unsafe_ptr())
        lie = _at[DType.int64](lies, 0)
    var constants: _Words[W]
    comptime if W == DType.uint64:
        constants = _at[DType.uint64](held.there_wide, mine).unsafe_bitcast[Scalar[W]]()
    else:
        constants = _at[DType.float32](held.there_narrow, mine).unsafe_bitcast[Scalar[W]]()
    ctx.enqueue_function[k_composed[W]](
        steps, constants, lie, _at[W](given, 0), _at[W](given, 1), _at[W](given, 2), _at[W](given, 3), _at[W](given, 4), _at[W](given, 5),
        _at[W](made, 0), _at[W](made, 1), _at[W](made, 2), _at[W](made, 3), _at[W](made, 4), _at[W](made, 5), Int64(n),
        _packed(held, same, spread), _number[W](ask, 0), _number[W](ask, 1), _number[W](ask, 2), _number[W](ask, 3), _number[W](ask, 4),
        _number[W](ask, 5), _number[W](ask, 6), _number[W](ask, 7),
        grid_dim=max(1, min(_MAX_BLOCKS, (n + _TPB - 1) // _TPB)), block_dim=_TPB,
    )
    for k in range(len(made)):  # small-loop(the call's answers)
        answer_land(ctx, made[k], ask.answers[k], n, ask.there, MEMBER_F64 if W == DType.uint64 else MEMBER_F32)
    ctx.synchronize()
    _ = len(given)  # read and written by the launch and the copies above
    _ = len(made)
    _ = len(layout)
    _ = len(lies)


# ---------------------------------------------------------------- the host


@always_inline
def _block_step[W: DType, OP: Int](values: _Words[W], into: Int, a: Int, b: Int, count: Int):
    """One step of `count` elements side by side, its operation known at compile time."""
    var dst = values.unsafe_offset(into * BLOCK)
    var x = values.unsafe_offset(a * BLOCK)
    var y = values.unsafe_offset(b * BLOCK)
    for e in range(count):  # native data loop (a block's elements)
        dst[unsafe_offset=e] = composed_value[W](OP, x[unsafe_offset=e], y[unsafe_offset=e])


def _block_chosen[W: DType](op: Int, values: _Words[W], into: Int, a: Int, b: Int, count: Int):
    """`_block_step` of the operation `op`: the one choice of a step of a block."""
    comptime for k in range(1, UO_LAST + 1):
        comptime if um_is_binary(k) or um_is_unary(k):
            if op == k:
                _block_step[W, k](values, into, a, b, count)
                return


def _host_task[W: DType](held: HeldProgram, ask: ComposedAsk, layout: List[Int64], same: Int, spread: Int, first: Int, end: Int):
    """Elements first .. end - 1, a block after another. The constants and the call's numbers are laid out once, a block wide each, so a step
    reads every operand alike."""
    var fixed = len(held.wide)
    var words = List[Scalar[W]](length=(held.registers + fixed) * BLOCK, fill=unum[W, 0.0]())
    var values = words.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
    for c in range(fixed):  # small-loop(the program's constants, once a task)
        var word: Scalar[W]
        comptime if W == DType.uint64:
            word = rebind[Scalar[W]](held.wide[c])
        else:
            word = rebind[Scalar[W]](held.narrow[c])
        for e in range(BLOCK):  # small-loop(a block)
            values[unsafe_offset=(held.registers + c) * BLOCK + e] = word
    for k in range(len(ask.numbers)):  # small-loop(the call's numbers, once a task)
        var word = _number[W](ask, k)
        for e in range(BLOCK):  # small-loop(a block)
            values[unsafe_offset=k * BLOCK + e] = word
    var lie = layout.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
    var steps = held.count()
    var at = first
    while at < end:  # native data loop (this task's blocks)
        var count = min(BLOCK, end - at)
        for k in range(held.arrays):  # small-loop(the call's arrays)
            var x = MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=ask.arrays[k].address)
            var into = values.unsafe_offset(Int(held.array_at[k]) * BLOCK)
            for e in range(count):  # native data loop (a block's elements)
                into[unsafe_offset=e] = x[unsafe_offset=_place(lie, same, spread, k, at + e)]
        for s in range(steps):  # the program's steps, in order (each reads what is before it)
            var w = s * COMPOSED_STEP_WORDS
            _block_chosen[W](Int(held.steps[w]), values, Int(held.steps[w + 1]), Int(held.steps[w + 2]), Int(held.steps[w + 3]), count)
        for k in range(len(held.answer_at)):  # small-loop(the call's answers)
            var y = MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=ask.answers[k])
            var source = values.unsafe_offset(Int(held.answer_at[k]) * BLOCK)
            for e in range(count):  # native data loop (a block's elements)
                y[unsafe_offset=at + e] = source[unsafe_offset=e]
        at += count
    _ = len(words)  # read and written through their pointers above
    _ = len(layout)


def _on_host[W: DType](held: HeldProgram, ask: ComposedAsk) raises:
    var n = ask.elements
    var same = 0
    var spread = 0
    var layout = _layout_of(ask, same, spread)
    var work = _WORK * (held.count() + 1) * n
    var tasks = max(host_predict_task_count_work(n, work), 1)
    # whole blocks a task, so a program of few elements is one block
    var chunk = ((n + tasks - 1) // tasks + BLOCK - 1) // BLOCK * BLOCK

    def task(t: Int) {imm held, imm ask, imm layout, imm same, imm spread, imm n, imm chunk}:
        if t * chunk < n:
            _host_task[W](held, ask, layout, same, spread, t * chunk, min((t + 1) * chunk, n))

    host_parallelize(task, tasks, work)


# ---------------------------------------------------------------- a call


def _made(program: HeldPointer) raises:
    """The program's steps, made at its first call under its own lock; afterwards one acquire load."""
    ref held = program[]
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](held.lock.unsafe_ptr())
    if shared_slot_published(word, len(held.lock)):
        return
    shared_slot_wait_lock(word)
    try:
        if not shared_slot_published(word, len(held.lock)):
            composed_make(held)
            shared_slot_publish(word, len(held.lock))
    finally:
        shared_slot_unlock(word)


def composed_run[DEVICE: Bool](ask: ComposedAsk) raises:
    """One call of a composed function (module note), on the column DEVICE names."""
    _made(ask.program)
    ref held = ask.program[]
    if len(ask.arrays) != held.arrays or len(ask.numbers) != held.numbers or len(ask.answers) != len(held.answer_at):
        raise Error("RuntimeError: mojolearn core: a function gives its stored program " + String(len(ask.arrays)) + " arrays, "
                    + String(len(ask.numbers)) + " numbers and room for " + String(len(ask.answers)) + " answers, and it takes "
                    + String(held.arrays) + ", " + String(held.numbers) + " and " + String(len(held.answer_at))
                    + " (an internal error; please report it)")
    if ask.elements < 1:
        return
    comptime if DEVICE:
        if ask.wide:
            _on_device[DType.uint64](held, ask)
        else:
            _on_device[DType.float32](held, ask)
    else:
        if ask.wide:
            _on_host[DType.uint64](held, ask)
        else:
            _on_host[DType.float32](held, ask)
