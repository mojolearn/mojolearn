# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from std.memory import bitcast
from autograd.tape import Tape, Tensor, BackwardRules
from sequence.exec_trait import Exec
from sequence.ops import Args, FP, OP_COPY
from autograd.ops import ADD, TANH
from autograd.checks.support import check_values
from autograd.rule_op_words import WIDE_SUM  # (lane w1457: run_wide_sum_fold)
from autograd.rule_op_words import WIDE_MATMUL  # (lane w1463: run_wide_matmul)
from autograd.rule_op_words import WIDE_COS, WIDE_SIN, WIDE_TANH, WIDE_UNARY  # (lane w1478: run_wide_functions)
from autograd.wide import wide_op


def run_lifecycle_checks[E: Exec](mut ex: E) raises:
    var tape = Tape()
    var x = tape.tensor(ex, [Float32(2), Float32(-3)], 1, 2, True)
    var xx = tape.multiply(ex, x, x)
    var branch = tape.add(ex, xx, x)
    var loss = tape.sum(ex, branch)
    tape.backward(ex, loss)
    check_values("diamond", tape.gradients(ex, x), [Float32(5), Float32(-5)])
    tape.backward(ex, loss, True)
    check_values("leaf_accumulation", tape.gradients(ex, x), [Float32(10), Float32(-10)])
    tape.backward(ex, loss)
    check_values("gradient_reset", tape.gradients(ex, x), [Float32(5), Float32(-5)])

    var detached = tape.detach(ex, x)
    var product = tape.multiply(ex, x, detached)
    var detached_loss = tape.sum(ex, product)
    tape.backward(ex, detached_loss)
    check_values("detach", tape.gradients(ex, x), [Float32(2), Float32(-3)])
    var unused_negative = tape.scalar(ex, -1, True)
    var unused_log = tape.log(ex, unused_negative)
    tape.backward(ex, loss)
    check_values("unreachable_branch", tape.gradients(ex, unused_negative), [Float32(0)])

    var refusals = 0
    try:
        tape.backward(ex, branch)
    except:
        refusals += 1
    var seed_bad = tape.scalar(ex, 1)
    try:
        tape.backward_from(ex, branch, seed_bad)
    except:
        refusals += 1
    var other = Tape()
    var foreign = other.scalar(ex, 2, True)
    try:
        var invalid = tape.add(ex, x, foreign)
    except:
        refusals += 1
    try:
        var invalid = tape.tensor(ex, [Float32(1)], 2, 2)
    except:
        refusals += 1
    try:
        var invalid = tape.reshape(ex, x, 0, 2)
    except:
        refusals += 1
    try:
        var invalid = tape.sum(ex, x, 2)
    except:
        refusals += 1
    try:
        tape.backward(ex, detached)
    except:
        refusals += 1
    var constant_scalar = tape.scalar(ex, 3)
    try:
        tape.backward(ex, constant_scalar)
    except:
        refusals += 1
    # An unknown custom VJP must refuse before changing established grads.
    var custom = tape.custom(ex, [x], tape.value(x), 1, 2, 123, Args())
    var custom_loss = tape.sum(ex, custom)
    try:
        tape.backward(ex, custom_loss)
    except:
        refusals += 1
    check_values("missing_rule_preserves_grads", tape.gradients(ex, x), [Float32(5), Float32(-5)])
    tape.reset()
    try:
        var invalid = tape.value(x)
    except:
        refusals += 1
    if refusals != 10:
        raise Error("autograd did not reject every invalid graph operation")

    # A repeated native training graph must not retain one set of buffers
    # per iteration. Once shapes stabilize both slots and capacities do too.
    var slots = 0
    var capacity = 0
    for iteration in range(30):
        tape.reset()
        var p = tape.tensor(ex, [Float32(2), Float32(3)], 1, 2, True)
        var squared = tape.multiply(ex, p, p)
        var objective = tape.mean(ex, squared)
        tape.backward(ex, objective)
        var total = 0
        for n in tape._capacities:
            total += n
        if iteration == 1:
            slots = len(tape._buffers)
            capacity = total
        elif iteration > 1 and (slots != len(tape._buffers) or capacity != total):
            raise Error("repeated graph grows tape storage")
    print("PASS lifecycle refusals=10 repeated_graphs=30")


def _upload[E: Exec](mut ex: E, dst: FP, mut values: List[Float32]) raises:
    ex.upload(dst, FP(unsafe_from_address=Int(values.unsafe_ptr())), len(values))


@fieldwise_init
struct _PassRules(BackwardRules):
    """Tag 7: an identity op, its upstream copied to its input's gradient.
    Tag 8: a pass-through recorded with custom_into_shared (its gradient
    is its input's), so it writes nothing."""
    def supports(self, tag: Int) -> Bool:
        return tag == 7 or tag == 8

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return False

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return False

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag == 7:
            var a = Args()
            a.p0 = upstream
            a.p1 = gradients[0]
            ex.launch[OP_COPY](a, rows[0] * cols[0])
        elif Int(gradients[0]) != Int(upstream):
            raise Error("pass-through: the shared gradient is not one buffer")


def run_alias_checks[E: Exec](mut ex: E) raises:
    """Aliasing and mutation refusals (plan NATIVE_AUTOGRAD (git history),
    "Aliasing and mutation"): overlapping caller storage, a seed over
    another gradient, backward after mark_mutated or a failed
    assert_unchanged are refused; the seed-in-place case is accepted."""
    var tape = Tape()
    var free_a = ex.alloc(2)
    var free_b = ex.alloc(2)
    var free_c = ex.alloc(2)
    var free_d = ex.alloc(4)
    var refusals = 0
    var x = tape.tensor(ex, [Float32(2), Float32(-3)], 1, 2, True)
    var w = tape.tensor(ex, [Float32(1), Float32(0), Float32(0), Float32(1)], 2, 2)
    # 1-3: variable_into's gradient destination over a recorded value, over
    # a recorded gradient, and over its own data
    try:
        var bad = tape.variable_into(ex, free_a, tape.value(x), 1, 2)
    except:
        refusals += 1
    try:
        var bad = tape.variable_into(ex, free_a, tape._nodes[x._index].grad, 1, 2)
    except:
        refusals += 1
    try:
        var bad = tape.variable_into(ex, free_a, free_a, 1, 2)
    except:
        refusals += 1
    # 4-5: linear_into / unary_into outputs over a recorded value
    try:
        var bad = tape.linear_into(ex, x, w, None, 0, tape.value(x))
    except:
        refusals += 1
    try:
        var bad = tape.unary_into(ex, x, TANH, tape.value(w))
    except:
        refusals += 1
    # 6: custom_into's output and gradient destination are one range
    try:
        var bad = tape.custom_into(ex, [x], free_a, free_a, 1, 2, 7, Args())
    except:
        refusals += 1
    # 7: binary_recorded's output over a recorded gradient
    try:
        var bad = tape.binary_recorded(ex, x, x, ADD, tape._nodes[x._index].grad)
    except:
        refusals += 1
    if len(tape._nodes) != 2:
        raise Error("a refused caller-storage record changed the graph")

    # Seed in place: binary_recorded's output holds a + b (computed here as
    # literals), its gradient lives in free_c and the seed is free_c itself.
    tape.reset()
    var a = tape.tensor(ex, [Float32(1), Float32(2)], 1, 2, True)
    var b = tape.tensor(ex, [Float32(3), Float32(4)], 1, 2, True)
    var sum_values: List[Float32] = [Float32(4), Float32(6)]
    _upload(ex, free_b, sum_values)
    var seed_values: List[Float32] = [Float32(1), Float32(-2)]
    _upload(ex, free_c, seed_values)
    var s = tape.binary_recorded(ex, a, b, ADD, free_b, free_c, True)
    var seed = tape.variable(ex, free_c, 1, 2, False)
    tape.backward_from(ex, s, seed)
    check_values("seed_in_place/a", tape.gradients(ex, a), [Float32(1), Float32(-2)])
    check_values("seed_in_place/b", tape.gradients(ex, b), [Float32(1), Float32(-2)])
    # 8: a seed over another tensor's gradient (a's)
    var over = tape.variable(ex, tape.gradient(a), 1, 2, False)
    try:
        tape.backward_from(ex, s, over)
    except:
        refusals += 1
    check_values("refused_seed_preserves_grads", tape.gradients(ex, a), [Float32(1), Float32(-2)])
    # A leaf root seeded in place: accepted alone, refused with accumulate (9).
    tape.reset()
    var leaf_values: List[Float32] = [Float32(5), Float32(7)]
    _upload(ex, free_a, leaf_values)
    _upload(ex, free_c, seed_values)
    var leaf = tape.variable_into(ex, free_a, free_c, 1, 2)
    var leaf_seed = tape.variable(ex, free_c, 1, 2, False)
    tape.backward_from(ex, leaf, leaf_seed)
    check_values("leaf_seed_in_place", tape.gradients(ex, leaf), [Float32(1), Float32(-2)])
    try:
        tape.backward_from(ex, leaf, leaf_seed, True)
    except:
        refusals += 1

    # A declared shared gradient (custom_into_shared) is accepted, with the
    # seed in that one range; a partial overlap of it stays refused (13).
    tape.reset()
    var src = tape.tensor(ex, [Float32(5), Float32(7)], 1, 2, True)
    _upload(ex, free_b, seed_values)
    var ident = tape.custom_into(ex, [src], free_a, free_b, 1, 2, 7, Args())
    var through = tape.custom_into_shared(ex, [ident], free_c, ident, 1, 2, 8, Args())
    var shared_seed = tape.variable(ex, free_b, 1, 2, False)
    tape.backward_with_rules(ex, through, shared_seed, _PassRules())
    check_values("shared_gradient", tape.gradients(ex, src), [Float32(1), Float32(-2)])
    try:
        var bad = tape.custom_into(ex, [src], free_d, free_b + 1, 1, 2, 7, Args())
    except:
        refusals += 1

    # mark_mutated: an output recorded before the mark refuses (10); one
    # recorded after it differentiates.
    tape.reset()
    var p = tape.tensor(ex, [Float32(2), Float32(3)], 1, 2, True)
    var old_square = tape.multiply(ex, p, p)
    var old_loss = tape.sum(ex, old_square)
    tape.mark_mutated(p)
    try:
        tape.backward(ex, old_loss)
    except:
        refusals += 1
    var new_square = tape.multiply(ex, p, p)
    var new_loss = tape.sum(ex, new_square)
    tape.backward(ex, new_loss)
    check_values("after_mark_mutated", tape.gradients(ex, p), [Float32(4), Float32(6)])

    # The version counter is PyTorch's (lane w998a): a backward is refused only when it NEEDS a value written in
    # place after it was recorded. By hand, a = (2, 3) written after the graph, b = (5, 7):
    #   sum(a + b): an addition saves nothing, so it runs: d/da = (1, 1)
    #   sum(a * b): the gradient of b needs a's old words: refused
    #   sum(exp(a)): exp saved its RESULT, not a: it runs; once that result is written too it is refused
    #   a reshape of a shares a's storage and version: sum(reshape(a) * b) is refused as the product is
    tape.reset()
    var va = tape.tensor(ex, [Float32(2), Float32(3)], 1, 2, True)
    var vb = tape.tensor(ex, [Float32(5), Float32(7)], 1, 2, True)
    var v_add = tape.add(ex, va, vb)
    var v_added = tape.sum(ex, v_add)
    var v_mul = tape.multiply(ex, va, vb)
    var v_product = tape.sum(ex, v_mul)
    var v_exp = tape.exp(ex, va)
    var v_exp_sum = tape.sum(ex, v_exp)
    var va_column = tape.reshape(ex, va, 2, 1)
    var vb_column = tape.reshape(ex, vb, 2, 1)
    var v_columns = tape.multiply(ex, va_column, vb_column)
    var v_viewed = tape.sum(ex, v_columns)
    tape.mark_mutated(va)
    var version_refusals = 0
    tape.backward(ex, v_added)
    check_values("version_addition_runs", tape.gradients(ex, va), [Float32(1), Float32(1)])
    try:
        tape.backward(ex, v_product)
    except:
        version_refusals += 1
    try:
        tape.backward(ex, v_viewed)
    except:
        version_refusals += 1
    tape.backward(ex, v_exp_sum)
    tape.mark_mutated(v_exp)
    try:
        tape.backward(ex, v_exp_sum)
    except:
        version_refusals += 1
    if tape.version(va) != 1 or tape.version(v_exp) != 1 or tape.version(vb) != 0 or version_refusals != 3:
        print("FAIL version counter", tape.version(va), tape.version(v_exp), tape.version(vb), version_refusals)
        raise Error("autograd's version counter did not refuse exactly the backwards that need a written value")

    # watch / assert_unchanged: unchanged passes; storage rewritten outside
    # the tape is caught (11) and the old consumers then refuse (12).
    tape.reset()
    var start_values: List[Float32] = [Float32(1), Float32(2), Float32(3), Float32(4)]
    _upload(ex, free_d, start_values)
    var v = tape.variable(ex, free_d, 2, 2)
    var v_square = tape.multiply(ex, v, v)
    var v_loss = tape.sum(ex, v_square)
    tape.watch(ex, v)
    tape.assert_unchanged(ex, v)
    var changed_values: List[Float32] = [Float32(1), Float32(2), Float32(3), Float32(5)]
    _upload(ex, free_d, changed_values)
    try:
        tape.assert_unchanged(ex, v)
    except:
        refusals += 1
    try:
        tape.backward(ex, v_loss)
    except:
        refusals += 1
    tape.reset()
    if refusals != 13:
        print("FAIL alias refusals", refusals, "of 13")
        raise Error("autograd did not refuse every aliasing or mutation violation")
    tape.release(ex)
    ex.free(free_a)
    ex.free(free_b)
    ex.free(free_c)
    ex.free(free_d)
    print("PASS alias refusals=13 seed_in_place=2 shared=1")
    run_wide_accumulation(ex)
    run_wide_sum_fold(ex)
    run_wide_matmul(ex)
    run_wide_functions(ex)


def run_wide_matmul[E: Exec](mut ex: E) raises:
    """lane w1463 (audit w1457a): THE MATRIX PRODUCT OF FLOAT64 NUMBERS IS ONE OPERATION (autograd/wide.mojo WIDE_MATMUL,
    autograd/wide_ops.mojo OP_WIDE_SUM with its terms made as products): each product rounded once, a number's K
    products added in the float32 sums' fixed order, no table of M x K x N products. a is (2, 66), b is (66, 2).
    a's row 0 holds 1 then 65 times 2^-53; row 1 holds 2 at k = 0, 3 at k = 65 and 0 between. b's column 0 holds 66
    ones, column 1 holds 66 twos. BY HAND:
      c[0][0]  run 0 (k 0 .. 63): 1 + 2^-53 sixty-three times, each a tie that rounds to the even 1: 1. Run 1 (k 64,
               65): 2^-52, exact. Their sum from +0.0: 1 + 2^-52. (One chain of 66 terms answers 1.)
      c[0][1]  the products are 2 and 2^-52: run 0 is 2 + 2^-52 sixty-three times, each a tie (the spacing at 2 is
               2^-51) that rounds to the even 2: 2. Run 1: 2^-51. The sum: 2 + 2^-51.
      c[1][0]  run 0: 2; run 1: 0 + 3; the sum: 5.      c[1][1]  4 + 6 = 10.
    Rows, columns, b's stride of 2 and the second run are each read by a number of the answer."""
    var tape = Tape()
    var tiny = Float64(1.0) / Float64(9007199254740992.0)  # 2^-53
    var left = List[Float64]()
    for k in range(66):
        left.append(Float64(1.0) if k == 0 else tiny)
    for k in range(66):
        var held = Float64(0.0)
        if k == 0:
            held = Float64(2.0)
        if k == 65:
            held = Float64(3.0)
        left.append(held)
    var right = List[Float64]()
    for _ in range(66):
        right.append(Float64(1.0))
        right.append(Float64(2.0))
    var a = tape.tensor(ex, _wide_words(left), 1, 264)
    var b = tape.tensor(ex, _wide_words(right), 1, 264)
    var x: List[Tensor] = [a, b]
    var ints: List[Int] = [WIDE_MATMUL, 2, 66, 2, 2, 2]
    var product = wide_op(tape, ex, x, ints)
    var found = tape.values(ex, product)
    var first = Float64(1.0) + Float64(1.0) / Float64(4503599627370496.0)  # 1 + 2^-52
    var second = Float64(2.0) + Float64(1.0) / Float64(2251799813685248.0)  # 2 + 2^-51
    var numbers: List[Float64] = [first, second, 5.0, 10.0]
    var wanted = _wide_words(numbers)
    if len(found) != 8:
        raise Error("a wide matrix product of (2, 66) and (66, 2) did not answer four float64 numbers")
    for k in range(8):
        if bitcast[DType.uint32](found[k]) != bitcast[DType.uint32](wanted[k]):
            print("FAIL wide matmul word", k, bitcast[DType.uint32](found[k]), bitcast[DType.uint32](wanted[k]))
            raise Error("a float64 matrix product was not its products added in runs of 64 and then their partials")
    tape.release(ex)
    print("PASS wide matmul numbers=4")


def run_wide_functions[E: Exec](mut ex: E) raises:
    """lane w1478: THE SINE, THE COSINE AND THE HYPERBOLIC TANGENT OF FLOAT64 NUMBERS are the wide operation's
    (autograd/wide.mojo WIDE_UNARY's WIDE_SIN, WIDE_COS, WIDE_TANH; autograd/wide_ops.mojo OP_WIDE_MORE_FIRST: the
    functions a float64 program's evaluator computes). At 0 and at x = 1e-9. BY HAND: sin(0) = 0, cos(0) = 1 and
    tanh(0) = 0, which every implementation answers exactly. sin(x) = x (1 - x^2 / 6 + ..) and tanh(x) = x (1 - x^2 / 3
    + ..): at 1e-9 the factor differs from 1 by under 4e-19, a three-hundredth of half a spacing of float64 (1.1e-16),
    so the float64 nearest the answer is x itself, and an answer within two spacings of x is asked (4.5e-25);
    cos(x) = 1 - x^2 / 2 = 1 - 5e-19, whose nearest float64 is 1: within 2.3e-16. A float32 sine of x is x's float32
    nearest, 2.8e-17 away, a hundred million spacings."""
    var tape = Tape()
    var given: List[Float64] = [0.0, 1e-9]
    var kinds: List[Int] = [WIDE_SIN, WIDE_COS, WIDE_TANH]
    var wanted: List[Float64] = [0.0, 1e-9, 1.0, 1.0, 0.0, 1e-9]
    var slack: List[Float64] = [0.0, 4.5e-25, 0.0, 2.3e-16, 0.0, 4.5e-25]
    for f in range(3):
        var x = tape.tensor(ex, _wide_words(given), 1, 4)  # (a tensor a function, as `run_wide_matmul` makes its operands)
        var operand: List[Tensor] = [x]
        var ints: List[Int] = [WIDE_UNARY, kinds[f]]
        var made = wide_op(tape, ex, operand, ints)
        var found = tape.values(ex, made)
        if len(found) != 4:
            raise Error("a wide function of two float64 numbers did not answer two float64 numbers")
        for k in range(2):
            var low = UInt64(bitcast[DType.uint32](found[2 * k]))
            var high = UInt64(bitcast[DType.uint32](found[2 * k + 1]))
            var number = bitcast[DType.float64]((high << UInt64(32)) | low)
            var off = number - wanted[2 * f + k]
            if not (off <= slack[2 * f + k] and off >= -slack[2 * f + k]):
                print("FAIL wide function", kinds[f], "of number", k, number, wanted[2 * f + k])
                raise Error("a float64 sine, cosine or hyperbolic tangent of the wide operation is not the function's value")
    tape.release(ex)
    print("PASS wide functions numbers=6")


def _wide_words(values: List[Float64]) -> List[Float32]:
    """The float32 words of float64 numbers, two a number, the low 32 bits first (autograd/wide_ops.mojo: a wide value)."""
    var words = List[Float32]()
    for k in range(len(values)):
        var bits = bitcast[DType.uint64](values[k])
        words.append(bitcast[DType.float32](UInt32(bits & UInt64(0xFFFFFFFF))))
        words.append(bitcast[DType.float32](UInt32(bits >> UInt64(32))))
    return words^


def run_wide_accumulation[E: Exec](mut ex: E) raises:
    """lane w1453 (~/mojolearn-evidence/w1453/design.md): TWO FLOAT64 ADJOINTS ARE ADDED AS FLOAT64 NUMBERS. A leaf of two
    wide values, (0.1, 3.0), is read twice by an addition; the seed is the wide values (0.1, 3.0). Each operand takes the
    seed, so the leaf's gradient is the seed plus the seed. BY HAND: with the leaf marked wide the two contributions are
    added as float64 numbers: (0.2, 6.0), word for word (0.1 + 0.1 is exact in binary64: one exponent more). Without the
    mark the tape adds the four float32 words, as it does for every float32 tensor: other words (the low word of 0.1,
    0x9999999A, is a float32 of its own, and twice it is not the low word of 0.2)."""
    var tape = Tape()
    var given: List[Float64] = [0.1, 3.0]
    var w = tape.tensor(ex, _wide_words(given), 1, 4, True)
    tape.mark_wide(w)
    tape.mark_wide(w)  # (told twice: marked once)
    if tape.wide_count() != 1 or not tape.is_wide(w):
        raise Error("a tensor marked wide twice is not marked once")
    var twice = tape.add(ex, w, w)
    var seed = tape.tensor(ex, _wide_words(given), 1, 4)
    tape.backward_from(ex, twice, seed)
    var found = tape.gradients(ex, w)
    var sums: List[Float64] = [Float64(0.1) + Float64(0.1), 6.0]
    var wanted = _wide_words(sums)
    for k in range(4):
        if bitcast[DType.uint32](found[k]) != bitcast[DType.uint32](wanted[k]):
            print("FAIL wide accumulation word", k, bitcast[DType.uint32](found[k]), bitcast[DType.uint32](wanted[k]))
            raise Error("two float64 adjoints of a wide tensor were not added as float64 numbers")
    # the same graph without the mark: the float32 words are added, as for every float32 tensor, and the list is empty
    tape.reset()
    if tape.wide_count() != 0:
        raise Error("a reset kept a wide mark")
    var plain = tape.tensor(ex, _wide_words(given), 1, 4, True)
    var plain_twice = tape.add(ex, plain, plain)
    var plain_seed = tape.tensor(ex, _wide_words(given), 1, 4)
    tape.backward_from(ex, plain_twice, plain_seed)
    var unmarked = tape.gradients(ex, plain)
    var same = True
    for k in range(4):
        same = same and bitcast[DType.uint32](unmarked[k]) == bitcast[DType.uint32](wanted[k])
    if same:
        raise Error("an unmarked tensor's contributions were added as float64 numbers")
    tape.release(ex)
    print("PASS wide accumulation numbers=2")


def run_wide_sum_fold[E: Exec](mut ex: E) raises:
    """lane w1457 (the brief's item 0): THE SUM OF FLOAT64 NUMBERS ALONG AN AXIS IS ADDED IN THE FLOAT32 SUMS' FIXED ORDER
    (autograd/wide_ops.mojo OP_WIDE_SUM: runs of 64 terms ascending from +0.0, then runs of 64 partials), no longer by one
    thread first to last. An array of 130 rows and 2 columns, summed along the rows (WIDE_SUM: 130 terms, 2 apart).
    Column 0 holds 1 then 129 times 2^-53; column 1 holds 130 ones. BY HAND, column 0: the first run (terms 0 .. 63) is
    1 + 2^-53 sixty-three times, each a tie between 1 and 1 + 2^-52 that rounds to the even 1: 1. The second run (terms
    64 .. 127) is 64 x 2^-53 = 2^-47, exact. The third (terms 128, 129) is 2^-52, exact. Their sum in order, from +0.0:
    1 + 2^-47 + 2^-52, every step exact. One chain first to last answers 1 (every addition the same tie). Column 1: 64 +
    64 + 2 = 130 either way (it shows each column reads its own terms)."""
    var tape = Tape()
    var tiny = Float64(1.0) / Float64(9007199254740992.0)  # 2^-53
    var given = List[Float64]()
    for j in range(130):
        given.append(Float64(1.0) if j == 0 else tiny)
        given.append(Float64(1.0))
    var source = tape.tensor(ex, _wide_words(given), 1, 520)
    var x: List[Tensor] = [source]
    var ints: List[Int] = [WIDE_SUM, 130, 2, 2]
    var summed = wide_op(tape, ex, x, ints)
    var found = tape.values(ex, summed)
    var first = Float64(1.0) + Float64(1.0) / Float64(140737488355328.0)  # 1 + 2^-47
    first = first + Float64(1.0) / Float64(4503599627370496.0)  # + 2^-52
    var sums: List[Float64] = [first, 130.0]
    var wanted = _wide_words(sums)
    if len(found) != 4:
        raise Error("a wide sum of two columns did not answer two float64 numbers")
    for k in range(4):
        if bitcast[DType.uint32](found[k]) != bitcast[DType.uint32](wanted[k]):
            print("FAIL wide sum fold word", k, bitcast[DType.uint32](found[k]), bitcast[DType.uint32](wanted[k]))
            raise Error("a float64 sum of 130 terms was not added in runs of 64 and then their partials")
    tape.release(ex)
    print("PASS wide sum fold terms=130 columns=2")
