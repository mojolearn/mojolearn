# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A UNIVERSAL DIFFERENTIAL EQUATION (C. Rackauckas et al., 2020): y' = physics(t, y, p) + network(y, w), the array its object holds and the
programs it stands for. Host, once a call, over a program's nodes and a network's layers, never over samples; no state.

THE PROGRAM. What a solver takes is one saved program: the caller's own inside it (sindy/program.mojo `_copied`) and the network's layers
behind it, h -> f(h W + b), the last one without f, added to the equations it is said to add to. Its inputs are the time, the state, of a
delay equation the delayed states, then THE NUMBERS: the physical term's inputs in their order, and the network's, W and b of each layer
a line each. So every solver, adjoint and optimizer of the library takes it as it takes any program.

NUMBERS THAT STAND STILL (`freed_record`). A program whose numbers are partly given is written over the free ones alone: an input of which some
are free is q S + c, S a matrix of 0 and 1 and c the given ones; one that is wholly free stays as it is, one that is wholly given is a
constant. A fit of the free numbers then has no column for the others.

THE ARRAY (`equation_words`): EQ_LEN words, lists of whole numbers, the delays as float64s, and each program as the library that holds one
(CustomLibrary's array, behind its length)."""
from checks.numerics import _nd_div, identical_sqrt
from randstreams.stream import rs_stream, rs_uniform_at
from sindy.admit import program_words
from sindy.library import library_expand, packed_checked
from sindy.program import _copied, _MATMUL, _ADD, _RESHAPE, _RESHAPE_N
from sindy.words import PK_LIBRARY
from usermodel.lower import UmRecord, um_plan_header
from usermodel.packing import number_at, number_put
from usermodel.record_writer import RecordReader as _Reader, RecordWriter as _Record, record_count as _product_of
from usermodel.words import UH_OUTN
comptime EQUATION_MAGIC = 0x53455155  # "SEQU"
comptime EQ_MAGIC = 0
comptime EQ_WORDS = 1
comptime EQ_KIND = 2
comptime EQ_STATES = 3
comptime EQ_NOISE_TYPE = 4   # sde.sdeint's spellings, in their order
comptime EQ_SDE_TYPE = 5
comptime EQ_ACTIVATION = 6   # the record's operation
comptime EQ_RIGHT = 7        # 1: a physical term
comptime EQ_NOISE = 8        # 1: a diffusion
comptime EQ_HISTORY = 9      # 1: a history
comptime EQ_LAGS = 10        # the delays
comptime EQ_LAG_INPUTS = 11  # the inputs that take the delayed states
comptime EQ_SIZES = 12       # the widths of the network's layers, its inputs' first; 0: none
comptime EQ_ADDS = 13        # the equations the network adds to
comptime EQ_PHYSICAL = 14    # the inputs that take the physical term's numbers
comptime EQ_LEN = 15

comptime KIND_ODE = 0
comptime KIND_SDE = 1
comptime KIND_DDE = 2

comptime PART_ALL = 0
comptime PART_PHYSICS = 1
comptime PART_NETWORK = 2
comptime PART_DIFFUSION = 3

#: the widest network, a layer
comptime _MOST_WIDTH = 65536


def record_inputs(record: UmRecord) raises -> List[Int]:
    """How many numbers each input of a program takes."""
    var r = _Reader()
    _ = r.take(record.ints)
    var counts = List[Int]()
    for _ in range(r.take(record.ints)):  # small-loop(the inputs)
        counts.append(_product_of(r.shape(record.ints)))
    return counts^


def record_answers(record: UmRecord) raises -> Int:
    """How many numbers a program answers; refused in the lowering's words where it is none a solver evaluates."""
    var wide = record.given.copy()
    wide.clear()
    return um_plan_header(record.lowered(List[Int](), wide), UH_OUTN)


def _inlined(mut w: _Record, record: UmRecord, sources: List[Int]) raises -> Int:
    """A program inside the record over `sources`, a line of numbers for each of its inputs; its answer, of its own shape."""
    var r = _Reader()
    var version = r.take(record.ints)
    var inputs = r.take(record.ints)
    var given = List[Int]()
    for k in range(inputs):  # small-loop(its inputs)
        var dims = r.shape(record.ints)
        if len(dims) == 2:
            given.append(w.node(_RESHAPE, [sources[k]], [dims[0], dims[1]]))
        else:
            given.append(sources[k])
    return _copied(w, record, r, version, inputs, given)


def freed_record(record: UmRecord, lead: Int, values: List[Float32], free: List[Bool]) raises -> UmRecord:
    """`record` with the numbers behind its first `lead` inputs held at `values` but for the `free` ones, which its inputs then are (module note)."""
    var counts = record_inputs(record)
    var answers = record_answers(record)
    var w = _Record()
    var many = List[Int]()  # the free numbers of each input
    var at = 0
    for k in range(len(counts)):  # small-loop(the inputs)
        if k < lead:
            w.inputs.append(counts[k])
            many.append(counts[k])
            continue
        var some = 0
        for e in range(counts[k]):  # admission: an input's numbers
            some += 1 if free[at + e] else 0
        at += counts[k]
        many.append(some)
        if some > 0:
            w.inputs.append(some)
    var sources = List[Int]()
    var next_input = 0
    at = 0
    for k in range(len(counts)):  # small-loop(the inputs)
        var count = counts[k]
        if k < lead or many[k] == count:
            sources.append(next_input)
            next_input += 1
            at += 0 if k < lead else count
            continue
        var held = List[Float32](length=count, fill=Float32(0))
        var lay = List[Float32](length=many[k] * count, fill=Float32(0))
        var placed = 0
        for e in range(count):  # admission: an input's numbers
            if free[at + e]:
                lay[placed * count + e] = Float32(1)
                placed += 1
            else:
                held[e] = values[at + e]
        at += count
        var row = w.constant(1, count, held^)
        if many[k] > 0:
            var given = w.node(_RESHAPE, [next_input], [1, many[k]])
            next_input += 1
            var spread = w.constant(many[k], count, lay^)
            var moved = w.node(_MATMUL, [given, spread], List[Int]())
            row = w.node(_ADD, [moved, row], List[Int]())
        sources.append(w.node(_RESHAPE_N, [row], [0, count]))
    var answer = _inlined(w, record, sources)
    var line = w.node(_RESHAPE_N, [answer], [0, answers])
    return w.finished(line, answers, record.what.copy())


def observed_record(record: UmRecord, states: Int, numbers: Int) raises -> UmRecord:
    """A program of the state alone, its inputs the state's numbers in their order, as one that takes what a right side takes: the time, the state
    and `numbers` numbers, the first and the last of which it does not read (integrate.multiple_shooting's observe)."""
    var counts = record_inputs(record)
    var w = _Record()
    w.inputs.append(1)
    w.inputs.append(states)
    if numbers > 0:
        w.inputs.append(numbers)
    var sources = List[Int]()
    if len(counts) == 1:
        sources.append(1)
    else:
        var line = w.node(_RESHAPE, [1], [1, states])
        var placed = 0
        for k in range(len(counts)):  # small-loop(its inputs)
            var cut = List[Float32](length=states * counts[k], fill=Float32(0))
            for e in range(counts[k]):  # small-loop(an input's numbers)
                cut[(placed + e) * counts[k] + e] = Float32(1)
            placed += counts[k]
            var lay = w.constant(states, counts[k], cut^)
            var row = w.node(_MATMUL, [line, lay], List[Int]())
            sources.append(w.node(_RESHAPE_N, [row], [0, counts[k]]))
    var answers = record_answers(record)
    var answer = _inlined(w, record, sources)
    var flat = w.node(_RESHAPE_N, [answer], [0, answers])
    return w.finished(flat, answers, record.what.copy())


struct Equation(Movable):
    """An equation as its array holds it. A program it has not is an empty list."""

    var kind: Int
    var states: Int
    var noise_type: Int
    var sde_type: Int
    var activation: Int
    var lags: List[Float64]
    var lag_inputs: List[Int]   # the numbers of each input that takes delayed states
    var sizes: List[Int]
    var reads: List[Int]        # the numbers of the state, then of the delayed states, the network takes
    var adds: List[Int]
    var physical: List[Int]     # the numbers of each of the physical term's own inputs
    var right: List[UmRecord]
    var noise: List[UmRecord]
    var history: List[UmRecord]

    def __init__(out self, kind: Int, states: Int):
        self.kind = kind
        self.states = states
        self.noise_type = 0
        self.sde_type = 1
        self.activation = 0
        self.lags = List[Float64]()
        self.lag_inputs = List[Int]()
        self.sizes = List[Int]()
        self.reads = List[Int]()
        self.adds = List[Int]()
        self.physical = List[Int]()
        self.right = List[UmRecord]()
        self.noise = List[UmRecord]()
        self.history = List[UmRecord]()

    def physical_numbers(self) -> Int:
        var total = 0
        for k in range(len(self.physical)):  # small-loop(the physical term's inputs)
            total += self.physical[k]
        return total

    def network_inputs(self) -> List[Int]:
        """The numbers of each of the network's inputs: W and b of each layer."""
        var counts = List[Int]()
        for l in range(len(self.sizes) - 1):  # small-loop(the layers)
            counts.append(self.sizes[l] * self.sizes[l + 1])
            counts.append(self.sizes[l + 1])
        return counts^

    def network_numbers(self) -> Int:
        var total = 0
        for l in range(len(self.sizes) - 1):  # small-loop(the layers)
            total += (self.sizes[l] + 1) * self.sizes[l + 1]
        return total

    def numbers(self) -> Int:
        return self.physical_numbers() + self.network_numbers()

    def lead(self, part: Int) -> Int:
        """The inputs of a part's program before its numbers."""
        return (1 if part == PART_NETWORK else 2) + len(self.lag_inputs)

    def first_weights(self, seed: UInt64) -> List[Float32]:
        """The network's first numbers: a layer's uniform in (-w, w), w = 1 / root(its inputs); its draws are stream 0 of the seed, in their order."""
        var made = List[Float32](capacity=self.network_numbers())
        var s = rs_stream(seed, UInt64(0))
        for l in range(len(self.sizes) - 1):  # small-loop(the layers)
            var reach = _nd_div(Float32(1), identical_sqrt(Float32(self.sizes[l])))
            for _ in range((self.sizes[l] + 1) * self.sizes[l + 1]):  # admission: a layer's numbers
                made.append(rs_uniform_at(s, UInt64(len(made)), -reach, reach + reach))
        return made^


def _network(mut w: _Record, eq: Equation, first: Int, weights: Int) raises -> Int:
    """The network's answer as a row of `states` numbers: its inputs the record's `first` and those behind it, its numbers' from `weights` on."""
    var none = List[Int]()
    var wide = eq.sizes[0]
    var h = -1
    var placed = 0
    for s in range(1 + len(eq.lag_inputs)):  # small-loop(the state, the delayed states)
        var count = eq.states if s == 0 else eq.lag_inputs[s - 1]
        var cut = List[Float32](length=count * wide, fill=Float32(0))
        var some = False
        var whole = count == wide
        for e in range(wide):  # small-loop(what the network reads)
            var at = eq.reads[e] - placed
            whole = whole and at == e
            if at >= 0 and at < count:
                cut[at * wide + e] = Float32(1)
                some = True
        placed += count
        if not some:
            continue
        var part = w.node(_RESHAPE, [first + s], [1, count])
        if not whole:
            var lay = w.constant(count, wide, cut^)
            part = w.node(_MATMUL, [part, lay], none)
        h = part if h < 0 else w.node(_ADD, [h, part], none)
    var layers = len(eq.sizes) - 1
    for l in range(layers):  # small-loop(the layers)
        var matrix = w.node(_RESHAPE, [weights + 2 * l], [eq.sizes[l], eq.sizes[l + 1]])
        var bias = w.node(_RESHAPE, [weights + 2 * l + 1], [1, eq.sizes[l + 1]])
        var turned = w.node(_MATMUL, [h, matrix], none)
        h = w.node(_ADD, [turned, bias], none)
        if l < layers - 1:
            h = w.node(eq.activation, [h], none)
    var answers = eq.sizes[layers]
    var every = answers == eq.states
    var place = List[Float32](length=answers * eq.states, fill=Float32(0))
    for e in range(answers):  # small-loop(the equations it adds to)
        every = every and eq.adds[e] == e
        place[e * eq.states + eq.adds[e]] = Float32(1)
    if every:
        return h
    var spread = w.constant(answers, eq.states, place^)
    return w.node(_MATMUL, [h, spread], none)


def part_record(eq: Equation, part: Int, where: String) raises -> UmRecord:
    """The program of a part (PART_*) of the equation (module note). That of PART_NETWORK takes no time; that of PART_DIFFUSION takes what
    PART_ALL's takes."""
    if (part == PART_PHYSICS and len(eq.right) == 0) or (part == PART_NETWORK and len(eq.sizes) == 0) or (part == PART_DIFFUSION and len(eq.noise) == 0):
        raise Error("ValueError: " + where + ": the equation has no " + ("physical term" if part == PART_PHYSICS
                    else ("network" if part == PART_NETWORK else "diffusion")))
    var w = _Record()
    if part != PART_NETWORK:
        w.inputs.append(1)
    var state = len(w.inputs)
    w.inputs.append(eq.states)
    w.inputs.extend(eq.lag_inputs.copy())
    if part != PART_NETWORK:
        w.inputs.extend(eq.physical.copy())
    var weights = len(w.inputs)
    if part != PART_PHYSICS and len(eq.sizes) > 0:
        w.inputs.extend(eq.network_inputs())
    var sources = List[Int]()
    for k in range(weights):  # small-loop(the inputs the caller's programs take)
        sources.append(k)
    if part == PART_DIFFUSION:
        var answers = record_answers(eq.noise[0])
        var spread = _inlined(w, eq.noise[0], sources)
        var flat = w.node(_RESHAPE_N, [spread], [0, answers])
        return w.finished(flat, answers, where + ": the diffusion")
    var row = -1
    if part != PART_NETWORK and len(eq.right) > 0:
        var moved = _inlined(w, eq.right[0], sources)
        row = w.node(_RESHAPE, [moved], [1, eq.states])
    if part != PART_PHYSICS and len(eq.sizes) > 0:
        var learned = _network(w, eq, state, weights)
        row = learned if row < 0 else w.node(_ADD, [row, learned], List[Int]())
    var line = w.node(_RESHAPE_N, [row], [0, eq.states])
    return w.finished(line, eq.states, where + ": the equation")


# ---------------------------------------------------------------- the array


def _put_list(mut words: List[UInt32], values: List[Int]):
    for k in range(len(values)):  # small-loop(a list of the description)
        words.append(UInt32(values[k]))


def equation_words(eq: Equation) raises -> List[UInt32]:
    var words = List[UInt32](length=EQ_LEN, fill=UInt32(0))
    words[EQ_MAGIC] = UInt32(EQUATION_MAGIC)
    words[EQ_KIND] = UInt32(eq.kind)
    words[EQ_STATES] = UInt32(eq.states)
    words[EQ_NOISE_TYPE] = UInt32(eq.noise_type)
    words[EQ_SDE_TYPE] = UInt32(eq.sde_type)
    words[EQ_ACTIVATION] = UInt32(eq.activation)
    words[EQ_RIGHT] = UInt32(len(eq.right))
    words[EQ_NOISE] = UInt32(len(eq.noise))
    words[EQ_HISTORY] = UInt32(len(eq.history))
    words[EQ_LAGS] = UInt32(len(eq.lags))
    words[EQ_LAG_INPUTS] = UInt32(len(eq.lag_inputs))
    words[EQ_SIZES] = UInt32(len(eq.sizes))
    words[EQ_ADDS] = UInt32(len(eq.adds))
    words[EQ_PHYSICAL] = UInt32(len(eq.physical))
    _put_list(words, eq.lag_inputs)
    _put_list(words, eq.sizes)
    _put_list(words, eq.reads)
    _put_list(words, eq.adds)
    _put_list(words, eq.physical)
    for k in range(len(eq.lags)):  # small-loop(the delays)
        number_put[DType.uint32](words, eq.lags[k])
    for k in range(len(eq.right)):  # small-loop(one or none)
        _put_program(words, eq.right[k])
    for k in range(len(eq.noise)):  # small-loop(one or none)
        _put_program(words, eq.noise[k])
    for k in range(len(eq.history)):  # small-loop(one or none)
        _put_program(words, eq.history[k])
    words[EQ_WORDS] = UInt32(len(words))
    return words^


def _put_program(mut words: List[UInt32], record: UmRecord) raises:
    var own = program_words(record, record_answers(record), List[String](), False)
    words.append(UInt32(len(own)))
    words.extend(own^)


struct _Cut(Movable):
    """An equation's words read in order, never behind their end."""

    var words: List[UInt32]
    var at: Int
    var wrong: String

    def __init__(out self, var words: List[UInt32], var wrong: String):
        self.words = words^
        self.at = EQ_LEN
        self.wrong = wrong^

    def need(self, count: Int) raises:
        if count < 0 or self.at + count > len(self.words):
            raise Error("TypeError: " + self.wrong)

    def whole(mut self, count: Int) raises -> List[Int]:
        self.need(count)
        var made = List[Int](capacity=count)
        for k in range(count):  # small-loop(a list of the description)
            made.append(Int(self.words[self.at + k]))
        self.at += count
        return made^

    def program(mut self, where: String) raises -> UmRecord:
        var length = self.whole(1)[0]
        self.need(length)
        var own = List[UInt32](capacity=length)
        own.extend(Span(self.words)[self.at : self.at + length])
        self.at += length
        return program_of(packed_checked(own^, PK_LIBRARY, self.wrong), where)


def program_of(words: List[UInt32], where: String) raises -> UmRecord:
    """The one program of a library that holds one."""
    var lib = library_expand(words, List[String](), 0, 0, where)
    if len(lib.programs) != 1:
        raise Error("TypeError: " + where + ": a damaged equation")
    ref held = lib.programs[0].record
    return UmRecord(held.ints.copy(), held.floats.copy(), held.params.copy(), held.given.copy(), where.copy())


def equation_read(var words: List[UInt32], where: String) raises -> Equation:
    """The equation an array holds; any other array is refused."""
    var wrong = where + ": equation must be a mojolearn.integrate.UniversalDE's, or the uint32 array universal_equation answers"
    if len(words) < EQ_LEN or Int(words[EQ_MAGIC]) != EQUATION_MAGIC or Int(words[EQ_WORDS]) != len(words):
        raise Error("TypeError: " + wrong)
    var head = List[Int](capacity=EQ_LEN)
    for k in range(EQ_LEN):  # small-loop(the description)
        head.append(Int(words[k]))
    var eq = Equation(head[EQ_KIND], head[EQ_STATES])
    eq.noise_type = head[EQ_NOISE_TYPE]
    eq.sde_type = head[EQ_SDE_TYPE]
    eq.activation = head[EQ_ACTIVATION]
    var c = _Cut(words^, wrong)
    eq.lag_inputs = c.whole(head[EQ_LAG_INPUTS])
    eq.sizes = c.whole(head[EQ_SIZES])
    eq.reads = c.whole(eq.sizes[0] if len(eq.sizes) > 0 else 0)
    eq.adds = c.whole(head[EQ_ADDS])
    eq.physical = c.whole(head[EQ_PHYSICAL])
    c.need(2 * head[EQ_LAGS])
    for k in range(head[EQ_LAGS]):  # small-loop(the delays)
        eq.lags.append(number_at[DType.uint32](c.words, c.at + 2 * k))
    c.at += 2 * head[EQ_LAGS]
    if head[EQ_RIGHT] != 0:
        eq.right.append(c.program(where))
    if head[EQ_NOISE] != 0:
        eq.noise.append(c.program(where))
    if head[EQ_HISTORY] != 0:
        eq.history.append(c.program(where))
    if c.at != len(c.words):
        raise Error("TypeError: " + wrong)
    return eq^


# ---------------------------------------------------------------- an equation made


def _places(given: List[Int], most: Int, name: String, where: String) raises -> List[Int]:
    """The places a list names among `most`, each once; none: all of them."""
    var made = List[Int]()
    if len(given) == 0:
        for k in range(most):  # small-loop(the places)
            made.append(k)
        return made^
    for k in range(len(given)):  # small-loop(the places)
        for e in range(k):  # small-loop(those before)
            if given[e] == given[k]:
                raise Error("ValueError: " + where + ": " + name + " names " + String(given[k]) + " twice")
        if given[k] < 0 or given[k] >= most:
            raise Error("ValueError: " + where + ": " + name + " holds numbers from 0 to " + String(most - 1) + ", got " + String(given[k]))
    return given.copy()


def network_added(mut eq: Equation, hidden: List[Int], activation: Int, reads: List[Int], adds: List[Int], where: String) raises:
    """The network of `hidden` layers put into the equation, over the numbers `reads` of the state and the delayed states, added to the equations
    `adds` (an empty list: all)."""
    var inputs = eq.states
    for k in range(len(eq.lag_inputs)):  # small-loop(the delayed states)
        inputs += eq.lag_inputs[k]
    eq.reads = _places(reads, inputs, String("network_inputs"), where)
    eq.adds = _places(adds, eq.states, String("network_outputs"), where)
    eq.activation = activation
    eq.sizes.append(len(eq.reads))
    for k in range(len(hidden)):  # small-loop(the layers)
        if hidden[k] < 1 or hidden[k] > _MOST_WIDTH:
            raise Error("ValueError: " + where + ": hidden_layer_sizes holds positive whole numbers, at most " + String(_MOST_WIDTH) + ", got "
                        + String(hidden[k]))
        eq.sizes.append(hidden[k])
    eq.sizes.append(len(eq.adds))


def right_added(mut eq: Equation, var record: UmRecord, where: String) raises:
    """The physical term put into the equation, its inputs read: t, y, of a delay equation the delayed states (an input each, or one of all), then
    its numbers."""
    var counts = record_inputs(record)
    var n = eq.states
    if len(counts) < 2 or counts[0] != 1 or counts[1] != n or record_answers(record) != n:
        raise Error("ValueError: " + where + ": the program of physics takes t, one number, and y, " + String(n) + " numbers, and answers dy/dt, "
                    + String(n) + " numbers")
    var at = 2
    if len(eq.lags) > 0:
        eq.lag_inputs.clear()
        if len(counts) > 2 and counts[2] == n * len(eq.lags):
            eq.lag_inputs.append(counts[2])
            at = 3
        else:
            for k in range(len(eq.lags)):  # small-loop(the delays)
                if 2 + k >= len(counts) or counts[2 + k] != n:
                    raise Error("ValueError: " + where + ": the program of physics takes the state at each of the " + String(len(eq.lags))
                                + " delays behind y, " + String(n) + " numbers each")
                eq.lag_inputs.append(n)
            at = 2 + len(eq.lags)
    for k in range(at, len(counts)):  # small-loop(its numbers' inputs)
        eq.physical.append(counts[k])
    eq.right.append(record^)


def noise_added(mut eq: Equation, var record: UmRecord, where: String) raises:
    """The diffusion put into the equation: it takes what the physical term takes."""
    var counts = record_inputs(record)
    var same = len(counts) == 2 + len(eq.physical) and counts[0] == 1 and counts[1] == eq.states
    for k in range(len(eq.physical)):  # small-loop(its numbers' inputs)
        same = same and counts[2 + k] == eq.physical[k]
    if not same:
        raise Error("ValueError: " + where + ": the program of diffusion takes what physics' takes: t, y and the same numbers")
    eq.noise.append(record^)


def history_added(mut eq: Equation, var record: UmRecord, where: String) raises:
    """The state before the first time."""
    var counts = record_inputs(record)
    if len(counts) != 1 or counts[0] != 1 or record_answers(record) != eq.states:
        raise Error("ValueError: " + where + ": the program of history takes t alone and answers the state, " + String(eq.states) + " numbers")
    eq.history.append(record^)
