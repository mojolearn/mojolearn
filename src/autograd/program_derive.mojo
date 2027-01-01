# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE OF A CAPTURED PROGRAM, AS A PROGRAM (lane w1301, 2026-12-31; the design: ~/mojolearn-evidence/w1301/
design.md section 3; the reference for the names and their meaning: JAX's public `jax.grad`, `jax.vjp`, `jax.jvp`; no
code of any implementation was read).

  program_vjp(p, argnums, with_value)   (inputs of p, a cotangent u of the output's shape) -> [the output,] J^T u in
                                        each asked input, in that input's shape
  program_grad(p, argnums)              (inputs of p) -> the gradient of p's one number in each asked input
  program_jvp(p, argnums)               (inputs of p, a tangent an asked input) -> the output, J t
  program_hvp_form(p, argnum)           (inputs of p, u of the output's shape, w of the input's) ->
                                        (sum_i u_i Hessian(output_i)) w, in the input's shape

ONE RULE SET, AND IT IS NOT THIS FILE'S. The reverse pass over a program's record exists: usermodel/lower.mojo
`_Adjoint`, `_adj_shape`, `_adj_pull`, `_adj_matmul`, `_adj_back` (lanes w1100, w1188: the continuous adjoint's form and
a linear operator's pullback). It writes the adjoint of every node as MORE NODES OF THE SAME LANGUAGE, so its answer is
a program like any other. This file reads a captured program into that pass, seeds it, and writes the nodes back as
an `OpsProgram`; it holds no derivative rule. What the pass differentiates is the user-model language (that file's
THE LANGUAGE: 27 operations, tensors of one or two dimensions, one output) and, since lane w1301b, the session's
operations that file has a rule for beside it (THE SESSION'S OPERATIONS: softmax, log_softmax, linear with its
activation, where, the comparisons, gelu's erf form, silu, leaky_relu, elu, the hard sigmoid and swish, clip, floor,
ceil, round, sign, the squared, absolute and logistic losses), which this file admits with a shape rule of its own
(`_session_shape`); everything else is refused in words here, before the pass, with the operation's name.
WHAT BLOCKS EACH REMAINING REFUSAL (brief w1301b item 4):
  a tensor of more than two dimensions     the pass's shape of a value is (rows, cols) (usermodel/lower.mojo `UmShape`,
      (so: conv2d, the pools, permute,     which the solvers' evaluator shares): every rule's broadcast and fold is
      the rank-N reductions, a batched     written on it. A rank-N shape there is a second shape type through every
      product)                             rule, not a rule more
  more than one output                     one seed, one answer of the pass (`_adj_back`); the Jacobians and Program.vjp
                                           of each output alone serve it (Program.vjp of a program cut to one output)
  an input of integer ids (embedding,      a value of ids has no (rows, cols) of numbers in the pass and no adjoint; the
      take, index, cross_entropy with      rule of each is a scatter of the upstream by the ids, which the language has
      class ids)                           no node for
  layer_norm, rms_norm, the transformer    their rules are written as fused kernels (autograd/kernels); a rule in nodes
      and recurrent layers, the losses     is the formula of autograd/higher.mojo `_layer_norm_vjp` for layer_norm,
      with options (Huber, a weight)       not yet restated here; each is one more rule of `_adj_wide_map` / `_adj_wide`
  cumsum, pad, expand, concat, narrow,     a rule each from the operation's own inverse (a reversed cumsum, a narrow, a
      max                                  sum over the repeated axis, narrows, a pad, a routed maximum): not written
  a call of the library (Session.function) its derivative is the function's registered rule, a backward PROGRAM built
                                           when the call's node is bound to tensors (autograd/function_rule_kit.mojo);
                                           inlining it here needs the rule's builder run without tensors, which the
                                           rule interface does not offer
  a draw (dropout, randperm), a block step no derivative as a program: the first draws, the second writes its operand

FORWARD MODE IS THE TRANSPOSE OF REVERSE MODE (`program_jvp`). No forward rule set exists and none is written. Pass 1
writes g_a = J_a^T u for a cotangent u that is a NODE of zeros; s = sum over a of sum(g_a * t_a) is linear in u, and
its gradient in u is J t. Pass 2 is the same reverse pass over the nodes that depend on u alone (every other value is
marked idle: `_Adjoint.idle`), seeded with 1. Every rule pass 2 applies reads operands that do not depend on u (the
slopes pass 1 computed from the forward values), so once the unread nodes are pruned (autograd/program_vmap.mojo
`program_prune`) nothing computed from the zeros is left: the forward values, the slopes, and one chain of linear
operations from the tangents to the answer. So `jacfwd` is SERVED, through double reverse, for the same 27 operations.

HIGHER ORDER. Every node the pass writes is of the language, so a derived program is derived again by the same pass:
grad of grad, the JVP of a gradient, `program_hvp_form` (pass 2 in the input, over everything that depends on it).

AT A KINK (audit w1333). The pass is told that a Session replays its answer (`_Adjoint.wide`), and its rules then have
the session's own convention there, the one a backward through the same program and Session.hvp have: relu, abs and the
absolute loss 0 at 0; leaky_relu and elu the lower slope at 0; a clip passes at its bounds; the hard sigmoid's ramp is
open; minimum and maximum give HALF to each operand at a tie; a power of two tensors answers 0 into the base where
the exponent is 0 and 0 into the exponent where the base is 0 and the exponent is not negative. A side of a kink is a
comparison, a constant of the graph, so a second derivative is that of the side the point is on (0 for a piecewise
linear operation), at the kink itself too. The solvers' lowerings of the same pass are not told so and write the nodes
they wrote (their evaluator has neither a comparison nor a where).

WHAT A SESSION'S REPLAY AND THE LOWERING READ DIFFERENTLY, and what is done about it. The lowering reads a one-dimensional
(k,) as the row (1, k) and a tensor without an axis as (1,); every adjoint value it writes is a matrix of its value's
(rows, cols). A session's replay broadcasts as NumPy does, which agrees with that reading for every operation the pass
writes (maps, pairs, scale, full of two dims, the matrix reshape, transpose and matmul of matrices, a matrix's sum down
its rows or along its columns). The answers are given the asked input's own recorded shape by one reshape at the end.
One reading was NOT shared and now is (lane w1301b): sum and mean (codes 15, 16) with axis 0 of a one-dimensional
tensor are "every element" to the lowering, and a session read them as the columns' sums of the row (1, k), no
reduction at all; the session's replay now reads them as the lowering does (autograd/ops_api.mojo, OPS_SUM).

CARE: reached by the derivative methods of a Program alone, once a call: host words, no launch. State: none. Unsafe
memory operations: none."""
from usermodel.lower import UmShape, _Adjoint, _AdjNode, _adj_back, _adj_shape, _language
from autograd.program import OpsProgram, PROGRAM_IN_FLOAT, PROGRAM_PARAM_WEIGHT
from autograd.program_tools import program_op_name
from autograd.program_vmap import program_like, program_prune, program_put
from autograd.rankn import ShapeN

#: the record's operation codes this file names (autograd/ops_api.mojo OPS_*; usermodel/lower.mojo keeps the same
#: numbers under the same names)
comptime _MUL = 4
comptime _ADD = 2
comptime _SUM = 15
comptime _MEAN = 16
comptime _RESHAPE_N = 33
comptime _SUM_N = 35
comptime _FUNCTION = 310
comptime _FUNCTION_OUTPUT = 311


def _in_language(code: Int) -> Bool:
    """Whether operation `code` is of the user-model language (usermodel/lower.mojo THE LANGUAGE; `_adj_shape` then
    checks its operands and words)."""
    return ((code >= 1 and code <= 16) or code == 29 or code == 30 or code == 33 or code == 35 or code == 36
            or code == 38 or code == 48 or code == 50 or code == 57 or code == 61 or code == 62 or code == 64
            or code == 65 or code == 66 or code == 67)


#: THE SESSION'S OPERATIONS THE REVERSE PASS HAS A RULE FOR BESIDE THE LANGUAGE (lane w1301b; usermodel/lower.mojo THE
#: SESSION'S OPERATIONS: `_adj_wide_map`, `_adj_wide`), by their codes (autograd/ops_api.mojo OPS_*)
comptime _SOFTMAX = 17
comptime _LOG_SOFTMAX = 18
comptime _LINEAR = 19
comptime _MSE = 24
comptime _MAE = 25
comptime _BCE_LOGITS = 27
comptime _GELU = 49
comptime _SILU = 51
comptime _LEAKY_RELU = 52
comptime _ELU = 53
comptime _HARD_SIGMOID = 54
comptime _HARD_SWISH = 55
comptime _CLIP = 56
comptime _FLOOR = 58
comptime _CEIL = 59
comptime _ROUND = 60
comptime _SIGN = 63
comptime _WHERE = 68
comptime _COMPARE = 69
comptime _LOGICAL = 70


def _of_session(code: Int) -> Bool:
    """Whether `code` is one of the session's operations the pass has a rule for beside the language's."""
    return (code == _SOFTMAX or code == _LOG_SOFTMAX or code == _LINEAR or code == _MSE or code == _MAE
            or code == _BCE_LOGITS or code == _GELU or (code >= _SILU and code <= _CLIP) or code == _FLOOR
            or code == _CEIL or code == _ROUND or code == _SIGN or code == _WHERE or code == _COMPARE
            or code == _LOGICAL)


def _spread(sa: UmShape, sb: UmShape, what: String, k: Int) raises -> UmShape:
    """The shape two operands broadcast to, as the lowering broadcasts (usermodel/lower.mojo `_adj_shape`'s rule of a
    pair)."""
    if not ((sa.rows == sb.rows or sa.rows == 1 or sb.rows == 1) and (sa.cols == sb.cols or sa.cols == 1 or sb.cols == 1)):
        raise Error("ValueError: " + what + ": node " + String(k) + ": operands of shapes that do not broadcast")
    return UmShape(sa.rank if sa.rank >= sb.rank else sb.rank, sb.rows if sa.rows == 1 else sa.rows,
                   sb.cols if sa.cols == 1 else sa.cols)


def _session_shape(b: _Adjoint, at: _AdjNode, n_floats: Int, what: String, k: Int) raises -> UmShape:
    """The shape of node `at`, one of `_of_session`'s operations, as a session computes it for tensors of one or two
    dimensions, with the forms its rule serves; any other form is refused in words that say which and why."""
    var code = at.code
    var na = len(at.refs)
    var ni = len(at.ints)
    var name = program_op_name(code)
    if na < 1 or na > 3:
        raise Error("ValueError: " + what + ": node " + String(k) + " (" + name + "): a damaged operand count")
    var sa = b.shape(at.refs[0])
    if code == _WHERE and na == 3:
        return _spread(_spread(sa, b.shape(at.refs[1]), what, k), b.shape(at.refs[2]), what, k)
    if (code == _COMPARE or code == _LOGICAL) and na == 2:
        return _spread(sa, b.shape(at.refs[1]), what, k)
    if code == _LINEAR and (na == 2 or na == 3) and ni >= 1:
        var sw = b.shape(at.refs[1])
        var out_in = ni > 1 and at.ints[1] == 1
        var inputs = sw.cols if out_in else sw.rows
        var outputs = sw.rows if out_in else sw.cols
        if sw.rank != 2 or sa.cols != inputs or at.ints[0] < 0 or at.ints[0] > 4:
            raise Error("ValueError: " + what + ": node " + String(k) + " (linear): the weight is a matrix whose "
                        + "inputs are the input's last dimension")
        if na == 3 and b.shape(at.refs[2]).count() != outputs:
            raise Error("ValueError: " + what + ": node " + String(k) + " (linear): the bias holds one number an output")
        return UmShape(2, sa.rows, outputs)
    if (code == _MSE or code == _MAE or code == _BCE_LOGITS) and na == 2 and ni >= 1:
        var sb = b.shape(at.refs[1])
        if sa.rows != sb.rows or sa.cols != sb.cols:
            raise Error("ValueError: " + what + ": node " + String(k) + " (" + name + "): a program is differentiated "
                        + "through a loss whose input and target have one shape")
        if at.ints[0] == 3:
            return sa
        if at.ints[0] != 0 and at.ints[0] != 1:
            raise Error("ValueError: " + what + ": node " + String(k) + " (" + name + "): a program is differentiated "
                        + "through a loss with reduction 'mean', 'sum' or 'none'")
        return UmShape(2, 1, 1)
    if na == 1:
        if code == _GELU and (ni < 1 or at.ints[0] != 0):
            raise Error("ValueError: " + what + ": node " + String(k) + " (gelu, approximate='tanh'): the pass has the "
                        + "rule of the erf form; record gelu with approximate='none', or take the gradient when the "
                        + "program runs (Program.vjp_if)")
        var floats = 1 if (code == _LEAKY_RELU or code == _ELU) else (2 if (code == _HARD_SIGMOID or code == _CLIP) else 0)
        if (code != _LINEAR and code != _MSE and code != _MAE and code != _BCE_LOGITS and code != _WHERE
                and code != _COMPARE and n_floats == floats):
            return sa  # (a map of one operand, softmax and log_softmax along the columns, a logical not)
    raise Error("ValueError: " + what + ": node " + String(k) + " (" + name + " with " + String(na) + " tensors): not a "
                + "form of the operation a program is differentiated through as a program; take the gradient when "
                + "the program runs (Program.vjp_if)")


def _matrix_of(s: ShapeN, what: String, role: String) raises -> UmShape:
    """A recorded shape as the lowering reads it: no axis (1,), one axis the row (1, k), two axes (rows, cols)."""
    if s.ndim == 0:
        return UmShape(1, 1, 1)
    if s.ndim == 1:
        return UmShape(1, 1, s.d[0])
    if s.ndim == 2:
        return UmShape(2, s.d[0], s.d[1])
    raise Error("ValueError: " + what + ": " + role + " has " + String(s.ndim) + " dimensions; a program is "
                + "differentiated into a program where its tensors have one or two (a gradient through any program "
                + "is taken when it runs: Program.vjp_if; per-unit gradients of a mapped program: vjp_if of the "
                + "mapped program with a seed of ones)")


struct _Reading(Movable):
    """A captured program read into the reverse pass: the pass's builder, every node so far as the pass reads one
    (`own`: the source's nodes, then the added nodes once `absorb` has read them back), the count of inputs of the
    derived program, the source's output there, and where the nodes not yet read back begin."""
    var b: _Adjoint
    var own: List[_AdjNode]
    var inputs: Int
    var answer: Int
    var word_at: Int
    var float_at: Int
    var what: String

    def __init__(out self, inputs: Int, var what: String):
        self.b = _Adjoint(inputs)
        # audit w1333: the derived program is replayed by a Session: the pass's rules have the session's own convention
        # at a kink, and a side of a kink is a constant of the graph (usermodel/lower.mojo `_Adjoint.wide`)
        self.b.wide = True
        self.own = List[_AdjNode]()
        self.inputs = inputs
        self.answer = 0
        self.word_at = 0
        self.float_at = 0
        self.what = what^

    def absorb(mut self):
        """The nodes the builder holds beyond the ones read so far, as the pass reads a node (their first float word is
        the builder's own: `_Adjoint.floats`, in node order). Once a pass."""
        var at = self.word_at
        var n = len(self.b.words)
        while at < n:  # driver-loop: over the added nodes' words, once a pass
            var code = Int(self.b.words[at])
            var na = Int(self.b.words[at + 1])
            var refs = List[Int]()
            for j in range(na):  # small-loop(a node's operands)
                refs.append(Int(self.b.words[at + 2 + j]))
            at += 2 + na
            var ni = Int(self.b.words[at])
            var ints = List[Int]()
            for j in range(ni):  # small-loop(a node's integer words)
                ints.append(Int(self.b.words[at + 1 + j]))
            at += 1 + ni
            var nf = Int(self.b.words[at])
            at += 1
            var first = self.b.floats[self.float_at] if nf > 0 else Float32(0.0)
            self.float_at += nf
            self.own.append(_AdjNode(code, refs^, ints^, first))
        self.word_at = at

    def idle_but(mut self, active: List[Int]):
        """Marks idle every value that depends on none of the values `active` (inputs or nodes): the pass writes no
        adjoint for it and none of what it alone would take (`_Adjoint.idle`). One walk of the nodes read so far."""
        var idle = List[Bool](length=self.inputs + len(self.own), fill=True)
        for j in range(len(active)):  # small-loop(the asked inputs, or the one cotangent)
            idle[active[j]] = False
        for node in range(len(self.own)):  # driver-loop: over the nodes read so far
            var v = self.inputs + node
            if not idle[v]:
                continue  # (an active node itself)
            var alone = True
            for e in range(len(self.own[node].refs)):  # small-loop(a node's operands)
                var rf = self.own[node].refs[e]
                alone = alone and (rf < 0 or idle[rf])
            idle[v] = alone
        self.b.idle = idle^


def _read(p: OpsProgram, extra: List[ShapeN], what: String) raises -> _Reading:
    """p read into the reverse pass, with `extra` more inputs behind its own (a cotangent, tangents): every input's and
    parameter's shape as the lowering reads it, every node checked (`_adj_shape`, the lowering's own shape rule) and put
    in its place, so that the float words of p keep their index. Refused in words: more than one output, an input of
    integer ids, a state parameter, a tensor of more than two dimensions, a call of the library, an operation outside
    the language, and the one reading a session does not share (the module note)."""
    if len(p.outs) != 1:
        raise Error("ValueError: " + what + ": the program answers " + String(len(p.outs)) + " outputs; a program is "
                    + "differentiated into a program where it answers one")
    var n_in = p.n_in
    var r = _Reading(n_in + len(extra), what.copy())
    for k in range(n_in):  # small-loop(the program's inputs)
        if p.in_kinds[k] != PROGRAM_IN_FLOAT:
            raise Error("TypeError: " + what + ": input " + String(k) + " holds integer ids, which have no derivative")
        r.b.shapes.append(_matrix_of(p.in_shapes[k], what, "input " + String(k)))
    for k in range(len(extra)):  # small-loop(the added inputs)
        r.b.shapes.append(_matrix_of(extra[k], what, "a tangent or a cotangent"))
    for j in range(len(p.params)):  # small-loop(the program's parameters)
        if p.param_kind(j) != PROGRAM_PARAM_WEIGHT:
            raise Error("ValueError: " + what + ": the program carries a state tensor (parameter " + String(j)
                        + "), which a step writes in place; such a program has no derivative as a program")
        r.b.pshapes.append(_matrix_of(p.param_shapes[j], what, "parameter " + String(j)))
    for k in range(p.n_nodes()):  # driver-loop: over the program's nodes, once a transform
        var code = p.code[k]
        if code == _FUNCTION or code == _FUNCTION_OUTPUT:
            raise Error("ValueError: " + what + ": node " + String(k) + " calls a function of the library "
                        + "(Session.function). Its derivative is the function's own rule, which is taken when the "
                        + "program runs: use Program.vjp_if, or a solver's own gradient; per-unit gradients are "
                        + "vjp_if of the mapped program (Program.vmap) with a seed of ones")
        var wide = _of_session(code)
        if not wide and not _in_language(code):
            raise Error("ValueError: " + what + ": node " + String(k) + " (" + program_op_name(code) + ") is not an "
                        + "operation a program is differentiated through as a program; write that part from "
                        + _language() + ", softmax, log_softmax, linear, where, the comparisons, gelu, silu, "
                        + "leaky_relu, elu, the hard sigmoid and swish, clamp and the squared, absolute and "
                        + "logistic losses, or take the gradient when the program runs (Program.vjp_if)")
        var refs = List[Int]()
        for j in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(a node's operands)
            var rf = p.args[j]
            refs.append(rf + len(extra) if rf >= n_in else rf)
        var ints = List[Int]()
        for j in range(p.i_at[k], p.i_at[k + 1]):  # small-loop(a node's integer words)
            ints.append(p.ints[j])
        # a reshape to a tensor without an axis: its shape is (1,), the lowering's reading of such a tensor, and THE NODE
        # IS KEPT AS RECORDED (audit w1333: the pass before wrote one more word into it, a reshape to (1,), so the value
        # Program.vjp and Program.jvp answer first had one axis where its recorded shape has none; the pass's rule of a
        # reshape reads its operand's shape alone, never the node's words)
        var no_axis = code == _RESHAPE_N and len(ints) == 1 and ints[0] == 0 and len(refs) == 1
        var nf = p.f_at[k + 1] - p.f_at[k]
        var taken = _AdjNode(code, refs^, ints^, p.fs[p.f_at[k]] if nf > 0 else Float32(0.0),
                             p.fs[p.f_at[k] + 1] if nf > 1 else Float32(0.0))
        var shape = UmShape(1, 1, 1)
        if no_axis:
            if r.b.shape(taken.refs[0]).count() != 1:
                raise Error("ValueError: " + what + ": node " + String(k) + " (reshape): a tensor without an axis holds "
                            + "one number")
        elif wide:
            shape = _session_shape(r.b, taken, nf, what, k)
        else:
            shape = _adj_shape(r.b, taken, nf, what, k)
        _ = r.b.put(code, taken.refs, taken.ints, nf, shape)
        r.own.append(taken^)
    var answer = p.outs[0]
    r.answer = answer + len(extra) if answer >= n_in else answer
    r.word_at = len(r.b.words)
    return r^


def _back(mut r: _Reading, answer: Int, seed: Int) raises -> List[Int]:
    """The reverse pass over the nodes read so far (usermodel/lower.mojo `_adj_back`): by value its adjoint's
    reference (-1: none), from `seed`, the adjoint of `answer`. The nodes are taken out of the reading for the call
    and put back (no two fields of it are lent at once)."""
    var own = List[_AdjNode]()
    swap(own, r.own)
    var what = r.what.copy()
    var first = r.inputs
    var adj = _adj_back(r.b, own, first, answer, seed, what)
    swap(own, r.own)
    return adj^


def _argnums(p: OpsProgram, argnums: List[Int], what: String) raises -> List[Int]:
    """The asked inputs: every one where none is named; each an input of p, once."""
    var asked = List[Int]()
    if len(argnums) == 0:
        for k in range(p.n_in):  # small-loop(the program's inputs)
            asked.append(k)
        return asked^
    for j in range(len(argnums)):  # small-loop(the asked inputs)
        var a = argnums[j]
        if a < 0 or a >= p.n_in:
            raise Error("ValueError: " + what + ": argnums names input " + String(a) + "; the program takes inputs 0 to "
                        + String(p.n_in - 1))
        for e in range(len(asked)):  # small-loop(the asked inputs)
            if asked[e] == a:
                raise Error("ValueError: " + what + ": argnums names input " + String(a) + " twice")
        asked.append(a)
    return asked^


def _shaped(mut r: _Reading, value: Int, like: UmShape, shape: ShapeN) -> Int:
    """`value` (-1: zeros of `like`) in the recorded shape `shape`: one reshape (the rank-N reshape's mode 0; a
    tensor without an axis takes no dim word)."""
    var v = value
    if v < 0:
        v = r.b.filled(like.rows, like.cols, Float32(0.0))
    var words: List[Int] = [0]
    for a in range(shape.ndim):  # small-loop(a shape's axes)
        words.append(shape.d[a])
    var operand: List[Int] = [v]
    return r.b.put(_RESHAPE_N, operand, words, 0, like)


def _written(p: OpsProgram, r: _Reading, in_shapes: List[ShapeN], outs: List[Int], out_shapes: List[ShapeN]) raises -> OpsProgram:
    """The builder's nodes as a program with p's parameters: p's own nodes first, their float words where they were
    (so p's kept numbers keep their index), then the added nodes with the builder's float words; the nodes no output
    reads pruned."""
    var q = program_like(p)
    q.n_in = len(in_shapes)
    q.in_shapes = in_shapes.copy()
    for _ in range(len(in_shapes)):  # small-loop(the derived program's inputs)
        q.in_kinds.append(PROGRAM_IN_FLOAT)
    var at = 0
    var n = len(r.b.words)
    var float_at = 0
    var own_floats = len(p.fs)
    while at < n:  # driver-loop: over the nodes' words, once a transform
        var code = Int(r.b.words[at])
        var na = Int(r.b.words[at + 1])
        var args = List[Int]()
        for j in range(na):  # small-loop(a node's operands)
            args.append(Int(r.b.words[at + 2 + j]))
        at += 2 + na
        var ni = Int(r.b.words[at])
        var ints = List[Int]()
        for j in range(ni):  # small-loop(a node's integer words)
            ints.append(Int(r.b.words[at + 1 + j]))
        at += 1 + ni
        var nf = Int(r.b.words[at])
        at += 1
        var floats = List[Float32]()
        for j in range(nf):  # small-loop(a node's float words)
            var index = float_at + j
            floats.append(p.fs[index] if index < own_floats else r.b.floats[index - own_floats])
        float_at += nf
        _ = program_put(q, code, args, ints, floats)
    if float_at != own_floats + len(r.b.floats):
        raise Error("RuntimeError: " + r.what + ": the derived program's float words do not add up (a defect of the "
                    + "transform, not of the program)")
    q.literals = p.literals.copy()
    for j in range(len(outs)):  # small-loop(the derived program's outputs)
        q.outs.append(outs[j])
    q.out_shapes = out_shapes.copy()
    return program_prune(q)


def program_vjp(p: OpsProgram, argnums: List[Int], with_value: Bool, what: String) raises -> OpsProgram:
    """THE PULLBACK (the module note): the program of (p's inputs, u) that answers [p's output when `with_value`,] then
    J^T u in each input of `argnums` (none named: every input), u a cotangent of the output's shape."""
    var asked = _argnums(p, argnums, what)
    var extra: List[ShapeN] = [p.out_shapes[0]]
    var r = _read(p, extra, what)
    var n_in = p.n_in
    r.idle_but(asked)
    var answer = r.answer
    var adj = _back(r, answer, n_in)
    var in_shapes = p.in_shapes.copy()
    in_shapes.append(p.out_shapes[0])
    var outs = List[Int]()
    var out_shapes = List[ShapeN]()
    if with_value:
        outs.append(r.answer)
        out_shapes.append(p.out_shapes[0])
    for j in range(len(asked)):  # small-loop(the asked inputs)
        var like = r.b.shape(asked[j])
        var made = _shaped(r, adj[asked[j]], like, p.in_shapes[asked[j]])
        outs.append(made)
        out_shapes.append(p.in_shapes[asked[j]])
    return _written(p, r, in_shapes, outs, out_shapes)


def program_grad(p: OpsProgram, argnums: List[Int], what: String) raises -> OpsProgram:
    """THE GRADIENT (the module note): the program of p's inputs that answers the gradient of p's one number in each
    input of `argnums`, in that input's shape. A program that answers more than one number is refused in words (JAX's
    grad refuses it too): the Jacobian is `jacrev` / `jacfwd`."""
    var asked = _argnums(p, argnums, what)
    var extra = List[ShapeN]()
    var r = _read(p, extra, what)
    if r.b.shape(r.answer).count() != 1:
        raise Error("ValueError: " + what + ": the program answers " + String(r.b.shape(r.answer).count()) + " numbers; "
                    + "a gradient is of one number (the derivative of every number is Program.jacrev or Program.jacfwd)")
    r.idle_but(asked)
    var seed = r.b.filled(1, 1, Float32(1.0))
    var answer = r.answer
    var adj = _back(r, answer, seed)
    var outs = List[Int]()
    var out_shapes = List[ShapeN]()
    for j in range(len(asked)):  # small-loop(the asked inputs)
        var like = r.b.shape(asked[j])
        var made = _shaped(r, adj[asked[j]], like, p.in_shapes[asked[j]])
        outs.append(made)
        out_shapes.append(p.in_shapes[asked[j]])
    return _written(p, r, p.in_shapes, outs, out_shapes)


def _contracted(mut r: _Reading, pulled: List[Int], asked: List[Int], first_tangent: Int) -> Int:
    """s = the sum over the asked inputs of sum(pulled_a * t_a), t_a the input `first_tangent` + its place among the
    asked: one number, in nodes of the language (-1: no asked input reaches the output)."""
    var total = -1
    for j in range(len(asked)):  # small-loop(the asked inputs)
        if pulled[asked[j]] < 0:
            continue
        var like = r.b.shape(asked[j])
        var tangent = r.b.laid(first_tangent + j, like.rows, like.cols)
        var product = r.b.two(_MUL, pulled[asked[j]], tangent)
        var operand: List[Int] = [product]
        var every: List[Int] = [0]
        var summed = r.b.put(_SUM_N, operand, every, 0, UmShape(1, 1, 1))
        if total < 0:
            total = summed
        else:
            total = r.b.two(_ADD, total, summed)
    return total


def program_jvp(p: OpsProgram, argnums: List[Int], what: String) raises -> OpsProgram:
    """THE PUSHFORWARD, BY TRANSPOSITION (the module note): the program of (p's inputs, a tangent an input of `argnums`,
    in their order) that answers p's output and J t, of the output's shape."""
    var asked = _argnums(p, argnums, what)
    var extra = List[ShapeN]()
    for j in range(len(asked)):  # small-loop(the asked inputs)
        extra.append(p.in_shapes[asked[j]])
    var r = _read(p, extra, what)
    var n_in = p.n_in
    var answer_like = r.b.shape(r.answer)
    # pass 1: J_a^T u for a cotangent u that is a node of zeros
    var u = r.b.filled(answer_like.rows, answer_like.cols, Float32(0.0))
    r.idle_but(asked)
    var answer = r.answer
    var pulled = _back(r, answer, u)
    var total = _contracted(r, pulled, asked, n_in)
    var pushed = -1
    if total >= 0:
        # pass 2: the gradient of s in u, over the nodes that depend on u alone
        r.absorb()
        var active: List[Int] = [u]
        r.idle_but(active)
        var seed = r.b.filled(1, 1, Float32(1.0))
        var back = _back(r, total, seed)
        pushed = back[u]
    var in_shapes = p.in_shapes.copy()
    for j in range(len(asked)):  # small-loop(the asked inputs)
        in_shapes.append(p.in_shapes[asked[j]])
    var tangent_out = _shaped(r, pushed, answer_like, p.out_shapes[0])
    var outs: List[Int] = [r.answer, tangent_out]
    var out_shapes: List[ShapeN] = [p.out_shapes[0], p.out_shapes[0]]
    return _written(p, r, in_shapes, outs, out_shapes)


def program_hvp_form(p: OpsProgram, argnum: Int, what: String, first: Int = -1) raises -> OpsProgram:
    """THE SECOND-ORDER FORM (the module note): the program of (p's inputs, u of the output's shape, w of input
    `first`'s shape) that answers, in input `argnum`'s shape, the gradient in input `argnum` of sum((J_first^T u) * w):
    (sum_i u_i d2 output_i / d first d argnum) w. `first` -1: `argnum` itself ((sum_i u_i Hessian(output_i)) w).
    Mapped over the bases of w and of u it is a block of the Hessian (autograd/program_transforms.mojo)."""
    var one: List[Int] = [argnum]
    var asked = _argnums(p, one, what)
    var other: List[Int] = [argnum if first < 0 else first]
    var pulled_in = _argnums(p, other, what)
    var extra: List[ShapeN] = [p.out_shapes[0], p.in_shapes[pulled_in[0]]]
    var r = _read(p, extra, what)
    var n_in = p.n_in
    r.idle_but(pulled_in)
    var answer = r.answer
    var pulled = _back(r, answer, n_in)
    var total = _contracted(r, pulled, pulled_in, n_in + 1)
    var second = -1
    if total >= 0:
        r.absorb()
        r.idle_but(asked)
        var seed = r.b.filled(1, 1, Float32(1.0))
        var back = _back(r, total, seed)
        second = back[asked[0]]
    var in_shapes = p.in_shapes.copy()
    in_shapes.append(p.out_shapes[0])
    in_shapes.append(p.in_shapes[pulled_in[0]])
    var like = r.b.shape(asked[0])
    var made = _shaped(r, second, like, p.in_shapes[asked[0]])
    var outs: List[Int] = [made]
    var out_shapes: List[ShapeN] = [p.in_shapes[asked[0]]]
    return _written(p, r, in_shapes, outs, out_shapes)
