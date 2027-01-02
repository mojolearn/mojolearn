# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVES OF A FLOAT64 SINE, COSINE AND HYPERBOLIC TANGENT INSIDE A STATEMENT (audit w1478a, 2027-01-02):
autograd/function_rule_state.mojo `_pull_wide`, which no function's rule reaches yet (pde.spectral_burgers holds its sines
as constants), so no verify test can: a statement is opened in float64 here, pulled, and the steps it wrote are run by the
wide operation on this column's executor. Called by checks/native_tests/autograd_gradients.mojo."""
from std.memory import bitcast
from sequence.exec_trait import Exec
from autograd.checks.lifecycle import _wide_words
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, rule_pull
from autograd.rankn import ShapeN
from autograd.rule_op_words import OPS_WIDE
from autograd.tape import Tape, Tensor
from autograd.wide import wide_op
from core.member_schema_types import SchemaValue

# the session's codes of the three functions (autograd/ops_api.mojo OPS_*)
comptime _SIN = 61
comptime _COS = 62
comptime _TANH = 8


def run_wide_adjoints[E: Exec](mut ex: E) raises:
    """y = f(x) at x = (1/2, -1/2), the gradient of y being g = (2, 1): the statement's gradient of x. BY HAND, g f'(x):
      sin    cos x is 0.8775825618903728 at both: (1.7551651237807455, 0.8775825618903728)
      cos    -sin x is -0.479425538604203 and +0.479425538604203: (-0.958851077208406, 0.479425538604203)
      tanh   1 - tanh(x)^2 = 1 / cosh(x)^2 = 2 / (1 + cosh 1) = 2 / 2.5430806348152437 = 0.7864477329659274 at both:
             (1.5728954659318548, 0.7864477329659274)
    Each is made of at most four roundings (the function within two spacings) of numbers of at most 2: 2e-15 is asked. A
    float32 derivative is 1e-8 off."""
    var codes: List[Int] = [_SIN, _COS, _TANH]
    var given: List[Float64] = [0.5, -0.5]
    var seed: List[Float64] = [2.0, 1.0]
    var wanted: List[Float64] = [
        1.7551651237807455, 0.8775825618903728, -0.958851077208406, 0.479425538604203, 1.5728954659318548, 0.7864477329659274,
    ]
    var extents: List[Int] = [2]
    var shape = ShapeN.of(extents)
    var shapes: List[ShapeN] = [shape]
    var ids: List[Bool] = [False]
    var call = RuleCall(String("a formula"), List[String](), List[SchemaValue](), List[String](), List[Int](), shapes, ids, shape, 0,
                        False)
    for f in range(3):  # small-loop(the three functions)
        var s = RuleStatement(call, 0)
        s.p.open_wide()
        var x = s.p.input(shape, False)
        var g = s.p.input(shape, False)
        s.p.set_wide(x)
        s.p.set_wide(g)
        var y = s.p._unary(codes[f], x)
        var by: List[Int] = [x]
        var grads = rule_pull(s, y, g, by)
        if grads[0] < 0:
            raise Error("a float64 sine, cosine or hyperbolic tangent gave its argument no gradient")
        var tape = Tape()
        var held = List[Tensor]()
        held.append(tape.tensor(ex, _wide_words(given), 1, 4))
        held.append(tape.tensor(ex, _wide_words(seed), 1, 4))
        for node in range(s.p.p.n_nodes()):  # small-loop(the statement's steps: under ten)
            if s.p.p.code[node] != OPS_WIDE:
                raise Error("the derivative of a float64 function holds a step that is not the wide operation's")
            var operands = List[Tensor]()
            for j in range(s.p.p.a_at[node], s.p.p.a_at[node + 1]):  # small-loop(a step's operands)
                operands.append(held[s.p.p.args[j]])
            var ints = List[Int]()
            for j in range(s.p.p.i_at[node], s.p.p.i_at[node + 1]):  # small-loop(a step's words)
                ints.append(s.p.p.ints[j])
            held.append(wide_op(tape, ex, operands, ints))
        var found = tape.values(ex, held[grads[0]])
        if len(found) != 4:
            raise Error("the gradient of two float64 numbers is not two float64 numbers")
        for k in range(2):  # small-loop(the two numbers)
            var low = UInt64(bitcast[DType.uint32](found[2 * k]))
            var high = UInt64(bitcast[DType.uint32](found[2 * k + 1]))
            var number = bitcast[DType.float64]((high << UInt64(32)) | low)
            var off = number - wanted[2 * f + k]
            if not (off <= 2e-15 and off >= -2e-15):
                print("FAIL wide adjoint", codes[f], "number", k, number, wanted[2 * f + k])
                raise Error("the derivative of a float64 sine, cosine or hyperbolic tangent is not the function's slope")
        tape.release(ex)
    print("PASS wide adjoints numbers=6")
