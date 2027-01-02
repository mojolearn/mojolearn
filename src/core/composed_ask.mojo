# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FUNCTION WHOSE BODY IS A STORED PROGRAM: what its entry holds and what it asks (lane w1474, 2027-01-02;
docs/plans/PROGRAMS_AS_DATA.md section 9, lane 0). A leaf: the program's text, the program once it is made, and the words of one
call. composed/run.mojo makes the program and runs it, in ONE compiled unit (capi/split/unit_composed.mojo) reached through
composed/seam_composed.mojo, so a family that states a function as a program compiles no evaluator and no kernel for it.

THE PROGRAM is a text in the family's own source (`composed/text.mojo` says how one is written). It is data to the evaluator: no
function is generated from it and no kernel is compiled for it. It is made ONCE a process, at the function's first call, and kept:

    struct Light(ComposedText): ..                                     # its `text()` is the program
    comptime _LIGHT = SharedSlot[ComposedHome[Light], _LIGHT_NAME, 1]  # a name a mode, as every slot that keeps a device buffer
    var ask = ComposedAsk(composed_held(_LIGHT.get_or_create_ptr()), ..)

A call then finds it by the pointer its own slot gives (the one probe of the process's table that every kept value costs), never by
a name among programs, and pays one acquire load to see that it is made.

THE FUNCTION'S ENTRY KEEPS ITS ADMISSION: its shapes, dtypes, refusals and answers are the entry's, before and after the seam. What the
runner is told is addresses, which of them lie on the device, and numbers of the call.

RESIDENCY IS THE RUNNER'S: an array lent on the device is read where it lies, an answer the entry made there is written there, and
nothing else crosses but the upload of a host array and the download of a host answer, whatever the program is.

Two libraries compile this file (the family's unit and the composed unit) over the same slot of the process: one state, and its
layout word (core/shared_slot.mojo) refuses another layout. UNSAFE MEMORY OPERATIONS: one pointer to the slot's own value, which the
process never frees."""
from max.gpu.host import DeviceBuffer

#: the most arrays, numbers and answers of one program (the kernel's own arguments: composed/run.mojo)
comptime COMPOSED_ARRAYS = 6
comptime COMPOSED_NUMBERS = 8
comptime COMPOSED_ANSWERS = 6
#: the axes of an answer
comptime COMPOSED_AXES = 8
#: the values a program keeps at one time (a device thread's own words)
comptime COMPOSED_REGISTERS = 32
#: the whole numbers of one step: its operation, the register it writes, and its two operands
comptime COMPOSED_STEP_WORDS = 4
#: the devices of a process (core/device_work_lock.mojo DEVICE_WORK_DEVICES), and where their words begin in `HeldProgram.lock`
comptime COMPOSED_DEVICES = 64
comptime COMPOSED_DEVICE_WORD = 2


struct HeldProgram(Movable):
    """One program, as its text and, from its first call on, as the steps the evaluator runs. Every list but the devices' copies is written
    once, under `lock`, before `lock`'s second word is published."""
    var text: String
    #: [the lock, 1 once the steps are made, then a word a device: 1 + its place in the `there_` lists once its copy is there, else 0]
    #: (core/shared_slot.mojo THE PUBLISHED WORD)
    var lock: List[Int64]
    #: COMPOSED_STEP_WORDS a step: an operation (usermodel/words.mojo UO_*), a register, two operands. Operand r < `registers` is a
    #: register, else constant r - registers; the second one of an operation of one value is what it takes beside it
    var steps: List[Int32]
    #: the constants in float64 words and in float32
    var wide: List[UInt64]
    var narrow: List[Float32]
    #: the call's numbers stand in registers 0 .. numbers - 1; array k is loaded into register array_at[k]
    var arrays: Int
    var numbers: Int
    var registers: Int
    var array_at: List[Int32]
    #: each answer's operand
    var answer_at: List[Int32]
    #: on a GPU library: [steps, array_at, answer_at] and the constants, a copy a device, sent at the first call there. Two devices' calls may
    #: run at one time, so a copy is appended under `lock`, with room made for every device before the first, and none is ever replaced
    var there_steps: List[DeviceBuffer[DType.int32]]
    var there_wide: List[DeviceBuffer[DType.uint64]]
    var there_narrow: List[DeviceBuffer[DType.float32]]

    def __init__(out self, var text: String):
        self.text = text^
        self.lock = List[Int64](length=COMPOSED_DEVICE_WORD + COMPOSED_DEVICES, fill=Int64(0))
        self.steps = List[Int32]()
        self.wide = List[UInt64]()
        self.narrow = List[Float32]()
        self.arrays = 0
        self.numbers = 0
        self.registers = 0
        self.array_at = List[Int32]()
        self.answer_at = List[Int32]()
        self.there_steps = List[DeviceBuffer[DType.int32]]()
        self.there_wide = List[DeviceBuffer[DType.uint64]]()
        self.there_narrow = List[DeviceBuffer[DType.float32]]()

    def count(self) -> Int:
        """The steps of one element."""
        return len(self.steps) // COMPOSED_STEP_WORDS


trait ComposedText:
    """A program stated by a family."""

    @staticmethod
    def text() -> String:
        """The program's text."""
        ...


struct ComposedHome[T: ComposedText](Defaultable, Movable):
    """What a function's slot keeps: its program (module note). Made without a side effect, as a slot's value must be."""
    var program: HeldProgram

    def __init__(out self):
        self.program = HeldProgram(Self.T.text())


comptime HeldPointer = Pointer[HeldProgram, MutUntrackedOrigin]


@always_inline
def composed_held[T: ComposedText, //](home: Pointer[ComposedHome[T], MutUntrackedOrigin]) -> HeldPointer:
    """The program a slot keeps."""
    return Pointer(to=home[].program).unsafe_origin_cast[MutUntrackedOrigin]()


struct ComposedArray(Copyable, Movable):
    """One array of a call, in the call's word: `strides` by axis of the answer, in elements (0: the array is repeated along it);
    empty: the array has the answer's shape, or one element."""
    var address: Int
    var there: Bool
    var count: Int
    var strides: List[Int]

    def __init__(out self, address: Int, there: Bool, count: Int):
        self.address = address
        self.there = there
        self.count = count
        self.strides = List[Int]()


struct ComposedAsk(Movable):
    """One call of a composed function (module note): the program, its arrays in the order its text names them, then its numbers, and
    where each answer's `elements` numbers go. `wide`: every array and answer is float64, and so is every step; else float32."""
    var program: HeldPointer
    var wide: Bool
    var arrays: List[ComposedArray]
    var numbers: List[Float64]
    var elements: Int
    #: the answer's extents, read where an array is repeated along an axis
    var shape: List[Int]
    var answers: List[Int]
    #: whether the answers lie on the device
    var there: Bool

    def __init__(out self, program: HeldPointer, wide: Bool, elements: Int, there: Bool):
        self.program = program
        self.wide = wide
        self.arrays = List[ComposedArray]()
        self.numbers = List[Float64]()
        self.elements = elements
        self.shape = List[Int]()
        self.answers = List[Int]()
        self.there = there

    def array(mut self, address: Int, there: Bool, count: Int):
        """One more array, of the answer's shape or of one element."""
        self.arrays.append(ComposedArray(address, there, count))

    def spread(mut self, address: Int, there: Bool, dims: List[Int]):
        """One more array of extents `dims`, which NumPy's rule repeats to `shape` (set before; the entry has refused one that does
        not broadcast)."""
        var count = 1
        for k in range(len(dims)):  # small-loop(the array's axes: at most 8)
            count *= dims[k]
        var made = ComposedArray(address, there, count)
        if count != 1 and count != self.elements:
            var ahead = len(self.shape) - len(dims)
            made.strides = List[Int](length=len(self.shape), fill=0)
            var step = 1
            for back in range(len(dims)):  # small-loop(as above, the last first)
                var k = len(dims) - 1 - back
                if dims[k] != 1:
                    made.strides[ahead + k] = step
                step *= dims[k]
        self.arrays.append(made^)
