# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN OPERATION OF NUMBERS IS ITS ANSWER (lane w1453, Fable, 2027-01-02; lane S13a's task 3: "no pass folds an operation
whose operands are all FULL nodes of a captured program"). A captured program states a constant as a `full` node (one
number, a shape). Where every operand of an elementwise operation is such a node, the operation's answer is a constant
too: `numbers_folded` writes it as ONE `full` node of the broadcast shape, and the operands go where nothing else reads
them (the caller's prune). A chain of such operations folds in one walk (a folded node is a constant for its readers).

WHAT IS FOLDED, AND WHY EACH WORD IS THE ONE THE RUN COMPUTED (the pass is ON in every build by that):
  add, subtract, multiply, divide     the float32 operation of the two words, on the host. One IEEE-754 operation of two
                                      float32 numbers has one answer, the correctly rounded one: the word a kernel of any
                                      vendor and the host column write (no fused multiply-add can form from one operation).
  scale (x * c)                       the same, of the constant's word and the factor's.
  minimum, maximum                    the smaller (larger) of two numbers that differ. A tie of +0 and -0 is left to the
                                      kernel (which zero it answers is its own).
  abs                                 the word with its sign cleared.
  relu                                the word where it is above 0, 0 where it is below. AT zero it is left (the sign of
                                      the answer is the kernel's).
WHAT IS NOT: anything whose answer or operand is NO NUMBER (a NaN's bits are the kernel's), and every other operation:
exp, log, sqrt, the trigonometric functions, sigmoid, tanh, softplus, erf and a power are each the kernel's own float32
body, whose word a float64 body rounded (equations/expr.mojo `_of_one`, which the equation systems fold their own
numbers by) is not in every case: folding them is another rounding, a `fast` relaxation, and is not written here.

THE FLUSH (lane w1463, 2027-01-02; lane w1470's task T1). A kernel never computes with a subnormal float32: every word
it loads and every word it stores goes through the one denormal seam (checks/numerics.mojo `ftz`: a subnormal becomes
its signed zero; sequence/ops.mojo `ld`, `st` and the pinned `add`, `sub`, `mul`, `div`), while a `full` node's word is
stored as it is. The fold computed the IEEE operation of the words as they stand, so 1e-5 / 1e-40 folded to 1e35 where
the run answers infinity, and 1e-30 * 1e-10 to 1e-40 where the run answers 0: every column folded alike, but an
optimized program and the same program unoptimized parted. THE FOLD NOW COMPUTES WHAT THE KERNEL COMPUTES, BY THE
KERNEL'S OWN SEAM: each operand through `ftz`, as `ld` loads it, and the answer by the pinned operation itself, which
flushes what it answers; no second rule of what a subnormal is stands here. A scale's factor is an argument of its
kernel, not a loaded word: with a subnormal factor the node stays an operation. Most such operations then stay
operations too, by the rule below (the number beside the word no longer rounds to the flushed word), and the ones that
fold (a maximum of a subnormal and 1) fold to the run's word. The 64-bit evaluation's subnormals (a float64 number
under 2.2250738585072014e-308) are that evaluation's own: a node that reads or answers one is not folded.
BITS CHANGE for a folded program that held a subnormal: it now answers what the unfolded program answers.

THE NUMBER BESIDE THE WORD (autograd/program_literals.mojo). A 64-bit evaluation of a saved program reads the number a
float word was rounded from. A folded node's number is the float64 operation of its operands' NUMBERS, what that
evaluation computed node by node, and the node is folded ONLY WHERE THAT NUMBER ROUNDS TO THE FOLDED WORD (the record's
own rule; it fails where the float32 and the float64 roundings part, and then the node stays an operation). So both
evaluations read what they read: the float32 one the same word, the 64-bit one the same number.

WHAT KEEPS A NODE AS IT IS: a value the caller marks (`kept_off`: written in place by an operation of the program, or on
a gradient's way in a training step), as the other structural passes keep off it; operands whose shapes do not
broadcast (the run's own refusal stays the run's).

THE NODES KEEP THEIR PLACES AND THEIR COUNT: a folded node stands where its operation stood, so every reference and the
caller's lists by node hold. WHO CALLS: autograd/program_optimize.mojo `_fold_numbers`, a graph pass of a captured
program's plan. A LEAF: the program's words alone; no session, no rule, no kernel.

CARE: once a plan of a program (a walk of its nodes; a rebuild only where something folds). Nothing per run, per
element or per step. State: none. Unsafe memory operations: none."""
from std.memory import bitcast
from autograd.program import OpsProgram
# lane w1463: the kernels' own denormal seam and pinned operations (module note THE FLUSH). Pure functions of numbers:
# the module stays a leaf of the program's words (no session, no rule, no launch)
from checks.numerics import ftz
from sequence.ops import add, sub, mul, div

comptime _ADD = 2
comptime _SUB = 3
comptime _MUL = 4
comptime _DIV = 5
comptime _RELU = 6
comptime _SCALE = 12
comptime _FULL = 30
comptime _ABS = 57
comptime _MINIMUM = 66
comptime _MAXIMUM = 67


def _bits(x: Float32) -> UInt32:
    return bitcast[DType.uint32](x)


def _rounds_to(number: Float64, word: Float32) -> Bool:
    """Whether `number` is a number whose float32 rounding is `word`, bit for bit (a NaN is none)."""
    if number != number or word != word:
        return False
    return _bits(Float32(number)) == _bits(word)


def _tiny(x: Float64) -> Bool:
    """Whether x is a float64 number below the least normal one and not 0 (a subnormal): the 64-bit evaluation's own
    to compute (module note THE FLUSH)."""
    return x != 0.0 and x < 2.2250738585072014e-308 and x > -2.2250738585072014e-308


def _pair(code: Int, given: Float32, other: Float32, an: Float64, bn: Float64, mut word: Float32,
          mut number: Float64) -> Bool:
    """The operation `code` of the words `given` and `other` and of the numbers they were rounded from, into `word` and
    `number`; False where it is not folded (the module note)."""
    if given != given or other != other or an != an or bn != bn:
        return False
    # lane w1463 (lane w1470's task T1; module note THE FLUSH): the operands as a kernel LOADS them (`ld`: `ftz`), and
    # the answer by the pinned operation the kernels call (sequence/ops.mojo `add`, `sub`, `mul`, `div`, each of which
    # flushes what it answers, as `st` does). A scale's factor is no loaded word: a subnormal one is the kernel's
    if _tiny(an) or _tiny(bn):
        return False
    var a = ftz(given)
    var b = ftz(other)
    if code == _SCALE:
        if _bits(b) != _bits(other):
            return False
        b = other
    if code == _ADD:
        word = add(a, b)
        number = an + bn
    elif code == _SUB:
        word = sub(a, b)
        number = an - bn
    elif code == _MUL or code == _SCALE:
        word = mul(a, b)
        number = an * bn
    elif code == _DIV:
        word = div(a, b)
        number = an / bn
    elif code == _MINIMUM or code == _MAXIMUM:
        if a == b:
            # (+0 and -0; or one word and two numbers, of which the 64-bit evaluation takes the one its own order says)
            if _bits(a) != _bits(b) or an != bn:
                return False
            word = a
            number = an
        elif (a < b) == (code == _MINIMUM):
            word = a
            number = an
        else:
            word = b
            number = bn
    else:
        return False
    if _tiny(number):
        return False
    return _rounds_to(number, word)


def _single(code: Int, given: Float32, an: Float64, mut word: Float32, mut number: Float64) -> Bool:
    """`_pair` for an operation of one operand."""
    if given != given or an != an:
        return False
    if _tiny(an):
        return False
    var a = ftz(given)  # lane w1463: the word as a kernel loads it (module note THE FLUSH)
    if code == _ABS:
        # (0 - a where a is not above 0: +0 for either zero, the word with its sign cleared)
        word = a
        if not (a > Float32(0)):
            word = Float32(0) - a
        number = an
        if not (an > 0.0):
            number = 0.0 - an
    elif code == _RELU:
        if a == Float32(0) or an == 0.0:
            return False
        if a > Float32(0):
            word = a
            number = an
        else:
            word = Float32(0)
            number = 0.0
    else:
        return False
    return _rounds_to(number, word)


def _broadcast(a: List[Int], b: List[Int], mut dims: List[Int]) -> Bool:
    """NumPy's broadcast of two shapes into `dims` (empty at the call); False where they do not meet."""
    var n = max(len(a), len(b))
    for k in range(n):  # small-loop(a shape's axes: at most 8)
        var i = k - (n - len(a))
        var j = k - (n - len(b))
        var x = a[i] if i >= 0 else 1
        var y = b[j] if j >= 0 else 1
        if x != y and x != 1 and y != 1:
            return False
        dims.append(x if x != 1 else y)
    return True


def numbers_folded(mut p: OpsProgram, kept_off: List[Bool], mut removable: List[Bool]) -> Int:
    """`p` with every operation of constants the module note names written as its answer; how many were (0: `p` is as it
    was, not rebuilt). `kept_off`: by value of `p` (an input, then a node), whether the pass keeps off it; a shorter
    list keeps off nothing past its end. `removable` (by node; may be empty): a constant a folded node read is marked,
    for the caller's prune, which keeps it where another node still reads it."""
    var count = p.n_nodes()
    var known = List[Bool](length=count, fill=False)
    var folded = List[Bool](length=count, fill=False)
    var words = List[Float32](length=count, fill=Float32(0))
    var numbers = List[Float64](length=count, fill=0.0)
    var shapes = List[List[Int]]()
    var literal = 0
    var literals = len(p.literals.at)
    var changed = 0
    for k in range(count):  # driver-loop: over the program's nodes, once a plan
        var dims = List[Int]()
        var code = p.code[k]
        var operands = p.a_at[k + 1] - p.a_at[k]
        var floats = p.f_at[k + 1] - p.f_at[k]
        # the number beside the node's first float word, where the program keeps one
        while literal < literals and p.literals.at[literal] < p.f_at[k]:  # small-loop(the program's kept numbers)
            literal += 1
        var own_word = p.fs[p.f_at[k]] if floats > 0 else Float32(0)
        var own_number = Float64(own_word)
        if floats > 0 and literal < literals and p.literals.at[literal] == p.f_at[k]:
            own_number = p.literals.value[literal]
        var off = p.n_in + k < len(kept_off) and kept_off[p.n_in + k]
        if code == _FULL and operands == 0 and floats == 1 and not off:
            for i in range(p.i_at[k], p.i_at[k + 1]):  # small-loop(a shape's axes)
                dims.append(p.ints[i])
            known[k] = len(dims) > 0
            words[k] = own_word
            numbers[k] = own_number
        elif not off and operands >= 1 and operands <= 2 and p.i_at[k + 1] == p.i_at[k]:
            var first = p.args[p.a_at[k]] - p.n_in
            var second = p.args[p.a_at[k] + 1] - p.n_in if operands == 2 else -1
            var word = Float32(0)
            var number = 0.0
            var made = False
            if first >= 0 and known[first] and operands == 1:
                if code == _SCALE and floats == 1:
                    made = _pair(code, words[first], own_word, numbers[first], own_number, word, number)
                elif floats == 0:
                    made = _single(code, words[first], numbers[first], word, number)
                if made:
                    dims = shapes[first].copy()
            elif first >= 0 and second >= 0 and known[first] and known[second] and floats == 0:
                if _broadcast(shapes[first], shapes[second], dims):
                    made = _pair(code, words[first], words[second], numbers[first], numbers[second], word, number)
            if made:
                known[k] = True
                folded[k] = True
                words[k] = word
                numbers[k] = number
                changed += 1
                if first < len(removable):
                    removable[first] = True
                if second >= 0 and second < len(removable):
                    removable[second] = True
            else:
                dims.clear()
        shapes.append(dims^)
    if changed == 0:
        return 0
    # the program again, a folded node a `full` in its place; a kept number moves with its float word
    var q = OpsProgram()
    q.live = p.live
    q.n_in = p.n_in
    q.in_shapes = p.in_shapes.copy()
    q.in_kinds = p.in_kinds.copy()
    q.params = p.params.copy()
    q.param_shapes = p.param_shapes.copy()
    q.param_kinds = p.param_kinds.copy()
    q.outs = p.outs.copy()
    q.out_shapes = p.out_shapes.copy()
    q.out_ids = p.out_ids.copy()
    literal = 0
    # lane w1456 (lane S10c's doubt): the numbers kept beside the CONSTANTS (autograd/program_literals.mojo: indices under
    # 0, counted over the parameters, which are q's in p's order) are carried as they are, first: the indices ascend.
    # Before, the walk below passed them by and a folded program read its constants' float32 words
    while literal < literals and p.literals.at[literal] < 0:  # small-loop(the constants' kept numbers)
        q.literals.at.append(p.literals.at[literal])
        q.literals.value.append(p.literals.value[literal])
        literal += 1
    for k in range(count):  # driver-loop: over the program's nodes, once a plan that folds
        while literal < literals and p.literals.at[literal] < p.f_at[k]:  # small-loop(the program's kept numbers)
            literal += 1
        if folded[k]:
            q.code.append(_FULL)
            for i in range(len(shapes[k])):  # small-loop(a shape's axes)
                q.ints.append(shapes[k][i])
            q.literals.keep(len(q.fs), words[k], numbers[k])
            q.fs.append(words[k])
            q.end_node()
            continue
        q.code.append(p.code[k])
        for i in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(a node's operands)
            q.args.append(p.args[i])
        for i in range(p.i_at[k], p.i_at[k + 1]):  # small-loop(a node's integer words)
            q.ints.append(p.ints[i])
        var moved = len(q.fs) - p.f_at[k]
        while literal < literals and p.literals.at[literal] < p.f_at[k + 1]:  # small-loop(one node's kept numbers)
            q.literals.at.append(p.literals.at[literal] + moved)
            q.literals.value.append(p.literals.value[literal])
            literal += 1
        for i in range(p.f_at[k], p.f_at[k + 1]):  # small-loop(a node's float words)
            q.fs.append(p.fs[i])
        q.end_node()
    swap(p, q)
    return changed
