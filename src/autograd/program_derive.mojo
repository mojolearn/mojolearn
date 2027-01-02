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
THE LANGUAGE: 30 operations, tensors of one or two dimensions, one output) and, since lane w1301b, the session's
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
  cumsum, expand, max                      a rule each from the operation's own inverse (a reversed cumsum, a sum over the
                                           repeated axis, a routed maximum): not written. (The slice, the concatenation and
                                           the pad are of the language: lane S9's rules, admitted by lane w1457)
  a call of the library (Session.function) NO LONGER REFUSED (lane w1418). Its derivative is the function's registered
                                           rule, a backward PROGRAM built when the call's node is bound to tensors
                                           (autograd/function_rule_kit.mojo), and its answer's shape is in no word of
                                           the program: the reverse pass cannot write it. A program that holds a call
                                           is differentiated WHEN IT RUNS, by one operation that holds the program
                                           (autograd/program_pull.mojo; the forms: the note before `_calls` below)
  a draw (dropout, randperm), a block step no derivative as a program: the first draws, the second writes its operand

FORWARD MODE IS THE TRANSPOSE OF REVERSE MODE (`program_jvp`). No forward rule set exists and none is written. Pass 1
writes g_a = J_a^T u for a cotangent u that is a NODE of zeros; s = sum over a of sum(g_a * t_a) is linear in u, and
its gradient in u is J t. Pass 2 is the same reverse pass over the nodes that depend on u alone (every other value is
marked idle: `_Adjoint.idle`), seeded with 1. Every rule pass 2 applies reads operands that do not depend on u (the
slopes pass 1 computed from the forward values), so once the unread nodes are pruned (autograd/program_vmap.mojo
`program_prune`) nothing computed from the zeros is left: the forward values, the slopes, and one chain of linear
operations from the tangents to the answer. So `jacfwd` is SERVED, through double reverse, for the same 30 operations.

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
# lane w1418: a program that calls the library is differentiated by the pull of a program (the note before `_calls`)
from autograd.op_declared import OPL_UNDECLARED, op_function_lifetime, op_is_elementary, op_lifetime
from autograd.program_pull import OPS_PROGRAM_PULL, PULL_UNITS_BASE, pull_lifted, pull_words
from autograd.program_random import program_node_random
from autograd.program_vmap import program_copy_node
# lane w1439: what the front says of a called function (a draw, the process's state), asked once a call of a transform
from autograd.program_vmap import _FUNCTION_PROCESS_STATE, _FUNCTION_UNSEEDED_FIXED
from autograd.program_calls import signature_takes_seed, _flags_of, _text_at
from core.verify_c import verify_c_function_find, verify_c_function_signature
from core.native_json_value import JsonDoc, JSON_NULL, json_kind, json_member, json_parse
from autograd.function_bind import fn_signature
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
    checks its operands and words). Lane w1457: with the slice 40, the concatenation 39 and the pad 73, which lane S9
    gave the language and its reverse pass (usermodel/lower.mojo `_adj_shape`, lines 1364 to 1376) after this list was
    written: a program that couples neighbours by slices (pde.method_of_lines writes them) was refused here by name while
    the pass below had its rules."""
    return ((code >= 1 and code <= 16) or code == 29 or code == 30 or code == 33 or code == 35 or code == 36
            or code == 38 or code == 39 or code == 40 or code == 48 or code == 50 or code == 57 or code == 61
            or code == 62 or code == 64 or code == 65 or code == 66 or code == 67 or code == 73
            or op_is_elementary(code))  # (audit w1474a: log1p .. tan; usermodel/lower.mojo `_adj_elementary`)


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
    var exact_at: Int
    var what: String

    def __init__(out self, inputs: Int, var what: String):
        self.exact_at = 0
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
            var node = _AdjNode(code, refs^, ints^, first)
            # lane w1453: the number the pass kept beside that word (`_Adjoint.exact`: by float word, ascending)
            while self.exact_at < len(self.b.exact.at) and self.b.exact.at[self.exact_at] < self.float_at:  # small-loop(the pass's numbers)
                self.exact_at += 1
            if nf > 0 and self.exact_at < len(self.b.exact.at) and self.b.exact.at[self.exact_at] == self.float_at:
                node.w = self.b.exact.value[self.exact_at]
            self.float_at += nf
            self.own.append(node^)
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
    var kept = 0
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
                        + _language() + ", softmax, log_softmax, linear, gelu, silu, "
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
        # lane w1453: the numbers its two words were rounded from, where p keeps them (by float word, ascending)
        while kept < len(p.literals.at) and p.literals.at[kept] < p.f_at[k]:  # small-loop(the program's kept numbers)
            kept += 1
        if nf > 0 and kept < len(p.literals.at) and p.literals.at[kept] == p.f_at[k]:
            taken.w = p.literals.value[kept]
            kept += 1
        if nf > 1 and kept < len(p.literals.at) and p.literals.at[kept] == p.f_at[k] + 1:
            taken.w1 = p.literals.value[kept]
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
    # lane w1456 (lane S10c's doubt: a program whose CONSTANTS hold float64 numbers, as pde.method_of_lines writes them, fell
    # back to their float32 words in a derived program): ALL of p's kept numbers: its float words' (their index is what it
    # was) and its constants' (indices under 0, counted over the parameters, which `program_like` copied in their order;
    # the nodes this pass adds bring no parameter). Lane w1453 kept the float words' alone here
    q.literals = p.literals.copy()
    # lane w1453: and the numbers the pass itself wrote that float32 rounded (a node's own number handed into its
    # derivative, 1 / sqrt 2, 1 / K: usermodel/lower.mojo `_Adjoint.exact`), behind p's float words as their words are
    for j in range(len(r.b.exact.at)):  # small-loop(the pass's numbers)
        q.literals.at.append(own_floats + r.b.exact.at[j])
        q.literals.value.append(r.b.exact.value[j])
    for j in range(len(outs)):  # small-loop(the derived program's outputs)
        q.outs.append(outs[j])
    q.out_shapes = out_shapes.copy()
    return program_prune(q)


# ---------------------------------------------------------------- a program that calls the library (lane w1418)
# THE DERIVATIVE OF A PROGRAM THAT CALLS THE LIBRARY IS TAKEN WHEN IT RUNS, AND ITS DERIVED PROGRAM SAYS SO WITH ONE
# OPERATION (autograd/program_pull.mojo, WHY AN OPERATION AND NOT NODES OF THE LANGUAGE: a call's answer has no shape
# in a program's words, and the reverse pass above needs every value's). Each form below is the form of the same name
# above, written with pulls:
#   vjp       (x, u) -> [p(x),] PULL[p, a](x, u) an asked input a
#   grad      (x)    -> PULL[p, a](x, 1)
#   jvp       (x, t) -> [p(x),] PULL[q1, u](x, 0, t; 1), q1(x, u, t) = sum_a sum(PULL[p, a](x, u) * t_a): the pull is linear
#                       in u, so the gradient of q1 in u is J t (FORWARD MODE IS THE TRANSPOSE OF REVERSE MODE, as above)
#   hvp_form  (x, u, w) -> PULL[q2, argnum](x, u, w; 1), q2(x, u, w) = sum(PULL[p, first](x, u) * w)
# A derived program holds pulls, so it is derived again by these same forms (`_calls`): grad of grad, the pushforward
# of a gradient, the second-order form and every map of them compose THROUGH A CALL as they do through session
# operations, by the rules of the functions called. WHAT IT COSTS A RUN, said once: a pull replays the program it
# holds, so a form that answers the value beside a derivative runs the program's forward twice (the value's own nodes,
# and the pull's replay). A derivative in SEVERAL inputs is ONE pull (`_pulls`: the asked inputs joined into a line;
# before, a replay an input). The Jacobian by rows is ONE pull of the program mapped over the rows
# (autograd/program_transforms.mojo `_jacrev_by_pull`; before, a replay a row); the other maps of a pull (the Jacobian
# by columns, the Hessian) write it once a unit (autograd/program_vmap.mojo): their mapped operand is the cotangent or
# an input of a pull INSIDE the held program, which a map of the forward does not reach.
# A program that calls nothing is derived as it was, node by node, and pays none of it.
comptime _FULL = 30


def _calls(p: OpsProgram) -> Bool:
    """Whether p holds a call of the library, one more output of one, or the pull of a program that does."""
    for k in range(p.n_nodes()):  # driver-loop: over the program's nodes, once a transform
        if p.code[k] == _FUNCTION or p.code[k] == _FUNCTION_OUTPUT or p.code[k] == OPS_PROGRAM_PULL:
            return True
    return False


#: what `_state_marks` answers of a call that holds a mark
comptime _MARKS_INSIDE = 0    # every state it takes was made by a node of the same program; it writes no tensor
comptime _MARKS_WRITES = 1    # it writes a tensor in place ("@inplace")
comptime _MARKS_OUTSIDE = 2   # a state it takes comes from outside the program (an input, a parameter), or is not read


def _state_marks(p: OpsProgram, k: Int) -> Int:
    """WHERE THE STATES THAT THE CALL AT NODE k TAKES COME FROM (lane w1418, task T5), read from the node's own words as
    autograd/op_declared.mojo `op_function_lifetime` reads its marks ([format 1, key low, key high, the path's byte
    count, its bytes, the arguments' byte count, the bytes of their JSON object]): "@inplace" anywhere: _MARKS_WRITES;
    each "@state" has to be followed by the one form a node's arguments give a tensor in, {"@input": N}, and operand N
    of the node has to be a value that a node of p made (a constructor's answer, a fit's): then the estimator is MADE
    INSIDE the program, every replay makes its own, and replaying the program changes nothing outside it. Anything
    else is _MARKS_OUTSIDE. Host words, once a marked call of a transform."""
    var first = p.i_at[k]
    var stop = p.i_at[k + 1]
    if stop - first < 5 or p.ints[first] != 1:
        return _MARKS_OUTSIDE
    var count = p.ints[first + 3]
    var at = first + 4 + count
    if count < 1 or at >= stop:
        return _MARKS_OUTSIDE
    var end = at + 1 + p.ints[at]
    if p.ints[at] < 0 or end > stop:
        return _MARKS_OUTSIDE
    var operands = p.a_at[k + 1] - p.a_at[k]
    var i = at + 1
    while i + 4 < end:  # small-loop(the bytes of one node's arguments, once a marked call of a transform)
        if p.ints[i] == 34 and p.ints[i + 1] == 64:  # '"@'
            if (p.ints[i + 2] == 105 and p.ints[i + 3] == 110 and p.ints[i + 4] == 112 and i + 5 < end
                    and p.ints[i + 5] == 108):  # "@inpl(ace)
                return _MARKS_WRITES
            if (i + 7 < end and p.ints[i + 2] == 115 and p.ints[i + 3] == 116 and p.ints[i + 4] == 97
                    and p.ints[i + 5] == 116 and p.ints[i + 6] == 101 and p.ints[i + 7] == 34):  # "@state"
                # behind it: a colon, an opening brace, "@input", a colon, the operand's number (spaces between)
                var j = i + 8
                var met = 0  # (the punctuation met: ':' then '{' then the word then ':')
                var number = -1
                while j < end and met < 4:  # small-loop(the bytes up to the operand's number)
                    var c = p.ints[j]
                    if c == 32:
                        j += 1
                    elif (met == 0 or met == 3) and c == 58:
                        met += 1
                        j += 1
                    elif met == 1 and c == 123:
                        met += 1
                        j += 1
                    elif (met == 2 and j + 7 < end and c == 34 and p.ints[j + 1] == 64 and p.ints[j + 2] == 105
                            and p.ints[j + 3] == 110 and p.ints[j + 4] == 112 and p.ints[j + 5] == 117
                            and p.ints[j + 6] == 116 and p.ints[j + 7] == 34):  # "@input"
                        met += 1
                        j += 8
                    else:
                        return _MARKS_OUTSIDE
                while j < end and p.ints[j] == 32:  # small-loop(spaces)
                    j += 1
                while j < end and p.ints[j] >= 48 and p.ints[j] <= 57:  # small-loop(the number's digits)
                    number = (0 if number < 0 else number * 10) + p.ints[j] - 48
                    j += 1
                if met < 4 or number < 0 or number >= operands:
                    return _MARKS_OUTSIDE
                if p.args[p.a_at[k] + number] < p.n_in:
                    return _MARKS_OUTSIDE  # (an input of the program, or a parameter: a state from outside)
        i += 1
    return _MARKS_INSIDE


def _call_varies(p: OpsProgram, k: Int) -> String:
    """WHY A REPLAY OF THE CALL AT NODE k MAY ANSWER OTHERWISE THAN ITS FIRST RUN, "" where it answers the same (lane
    w1439; audit w1430, T2; the rule as the orchestrator set it, 2027-01-01). A draw whose seed is a STATED VALUE OF
    THE CALL is a fixed function of the call's inputs: the draws are held, its pathwise derivative is defined, and it
    is served as every call is. What varies between replays, and is said here:
      the function reads or writes the process's state    mojolearn_function_describe's flag (the schema's "process_state")
      an unseeded draw                                    the function takes a seed or a generator (a parameter of its
                                                          signature whose name holds seed / random / rng / generator) and
                                                          THE CALL'S OWN WORDS leave it out or give None, AND the
                                                          function's row does not say that a seed left out is a fixed
                                                          number (describe's MOJOLEARN_FUNCTION_UNSEEDED_FIXED, lane
                                                          w1453: the generator writes it from the seeds' defaults and
                                                          "none" codes, or the row states it). Without that word the
                                                          draw may be a new one a call (a splitter) or the stream that
                                                          moves between calls (generator=None)
    A seed given as a number, a list of numbers or a tensor of the program is stated. A generator OBJECT that a call
    advances reaches a call as a state ("@state"), which is the marks' to refuse (`_state_marks`), never this function's.
    A signature that names a draw in no parameter (an answer's name, the function's own) states nothing a call could
    give: said too, the safe side. "" where the front does not answer (a function this library does not know: its node
    refuses in its own words when it runs). Three questions of the front and one reading of the node's arguments, once
    a call node of a transform."""
    # lane w1446 (audit w1445, F6 and the two smaller parts of F1). A function the front does not know answers "" (its
    # node refuses in its own words when it runs); a KNOWN function whose signature or arguments cannot be read is said
    # to be unreadable, the safe side (it counted as "answers the same"). A seed's parameter is one NAMED as a seed or a
    # generator is (`_seed_named`: "bin_seeding" and "ic_generator" hold the words and are none), and a function with
    # two of them (a seed and its older spelling) is stated where the call gives one.
    var at = 0
    var stop = 0
    var function = 0
    try:
        at = p.i_at[k] + 3
        stop = p.i_at[k + 1]
        var path = _text_at(p.ints, at, stop)
        function = verify_c_function_find(path)
    except:
        return String("")
    try:
        var flags = _flags_of(function)  # (read once)
        if (flags & _FUNCTION_PROCESS_STATE) != 0:
            return String("reads or writes the process's state")
        if (flags & _FUNCTION_UNSEEDED_FIXED) != 0:
            # lane w1453 (audit w1445, F1): the schema says what a seed left out means here, a fixed number (a default,
            # a "none" code, or a body that asks core/seed_none.mojo with a fixed group): every replay draws the same
            return String("")
        var text = verify_c_function_signature(function)
        if not signature_takes_seed(text):
            return String("")
        # the call's arguments: [their byte count, the bytes of their JSON object] behind the path
        if at >= stop or p.ints[at] < 0 or at + 1 + p.ints[at] > stop:
            return String("has arguments that could not be read, so what a replay of it answers is not known")
        var count = p.ints[at]
        var raw = List[UInt8](capacity=max(count, 1))
        for i in range(count):  # small-loop(the bytes of one node's arguments)
            raw.append(UInt8(p.ints[at + 1 + i]))
        var doc = JsonDoc()
        var root = json_parse(doc, raw)
        var sig = fn_signature(text)
        var seeds = 0
        var stated = 0
        var unsaid = String("")
        for j in range(len(sig.taken)):  # small-loop(the function's arguments)
            var name = sig.taken[j].name.copy()
            if not _seed_named(name):
                continue
            seeds += 1
            var given = json_member(doc, root, name)
            if given < 0 or json_kind(doc, given) == JSON_NULL:
                if unsaid.byte_length() == 0:
                    unsaid = name.copy()
            else:
                stated += 1
        if seeds == 0:
            # (the signature holds one of the words in no parameter that is a seed's: nothing a replay draws anew)
            return String("")
        if stated == 0:
            return (String("draws, and this call states no seed ('") + unsaid + "' is left out or None: what an unseeded "
                    + "draw answers is not held from one run to the next; give '" + unsaid + "' a number)")
        return String("")
    except:
        return String("has a signature or arguments that could not be read, so what a replay of it answers is not known")


def _seed_named(name: String) -> Bool:
    """Whether a parameter of this name is a seed's or a generator's, by the names the schema gives them (audit w1445, F1:
    tools/ops/gen_function_schema.py's own list)."""
    return (name == "random_state" or name == "seed" or name == "rng" or name == "random_seed" or name == "sampling_seed"
            or name == "qrng" or name == "generator")


def _pull_admit(p: OpsProgram, asked: List[Int], what: String) raises:
    """WHAT A PROGRAM THAT IS DIFFERENTIATED BY A PULL MAY HOLD, refused in words that name the operation. A pull
    replays the program, recorded, each time it runs, and a derived form may replay it more than once a run, so the
    program must answer the same on every replay and change nothing: no operation that draws, none that writes an
    operand or carries state (`op_lifetime` says of each: OPL_UNDECLARED is not read to be either), no call that
    writes a tensor in place or takes an estimator's state (`op_function_lifetime`: the node's own marks), no call
    whose function draws or touches the process's state (`_call_varies`: the front's word of the function), none of
    the operations that run a program of their own (the session's replay inside a pull has no branch for them)."""
    if len(p.outs) != 1:
        raise Error("ValueError: " + what + ": the program answers " + String(len(p.outs)) + " outputs; a program is "
                    + "differentiated into a program where it answers one")
    if len(p.out_ids) > 0 and p.out_ids[0] != 0:
        raise Error("TypeError: " + what + ": the program's output holds integer words, which have no derivative")
    for j in range(len(asked)):  # small-loop(the asked inputs)
        if p.in_kinds[asked[j]] != PROGRAM_IN_FLOAT:
            raise Error("TypeError: " + what + ": input " + String(asked[j]) + " holds integer ids, which have no "
                        + "derivative")
    for j in range(len(p.params)):  # small-loop(the program's parameters)
        if p.param_kind(j) != PROGRAM_PARAM_WEIGHT:
            raise Error("ValueError: " + what + ": the program carries a state tensor (parameter " + String(j)
                        + "), which a step writes in place; such a program has no derivative as a program")
    for k in range(p.n_nodes()):  # driver-loop: over the program's nodes, once a transform
        var code = p.code[k]
        if code == _FUNCTION_OUTPUT or code == OPS_PROGRAM_PULL:
            continue
        if code == _FUNCTION:
            if op_function_lifetime(p.ints, p.i_at[k], p.i_at[k + 1]) == OPL_UNDECLARED:
                # lane w1418, task T5: AN ESTIMATOR MADE INSIDE THE PROGRAM IS SERVED (a constructor's node, its fit, its
                # method: every replay makes and fits its own, the same way, and nothing outside the program is
                # written). What stays refused, each by its name: a tensor written in place, and a state that comes
                # from outside the program, which a replay would write again
                var marks = _state_marks(p, k)
                if marks == _MARKS_WRITES:
                    raise Error("ValueError: " + what + ": node " + String(k) + " is a call of the library that writes a "
                                + "tensor in place (\"@inplace\"); the derivative of a program that calls the library "
                                + "replays the program when it runs, so every call of it must leave what it was given "
                                + "as it was. Take this gradient when the program runs (Program.vjp_if)")
                if marks == _MARKS_OUTSIDE:
                    raise Error("ValueError: " + what + ": node " + String(k) + " is a call of the library that takes an "
                                + "estimator's state made outside the program (\"@state\" of an input); the derivative "
                                + "of a program that calls the library replays the program when it runs, and a replay "
                                + "would fit or write that estimator again. Make the estimator inside the program (its "
                                + "constructor, its fit and its method as nodes of it), or take this gradient when the "
                                + "program runs (Program.vjp_if)")
            else:
                # lane w1439 (audit w1430, T2): the marks above are the NODE's; whether two runs of one call answer the
                # same is the function's and the call's own words' (`_call_varies`: a draw with a stated seed is served)
                var why = _call_varies(p, k)
                if why.byte_length() > 0:
                    raise Error("ValueError: " + what + ": node " + String(k) + " is a call of the library whose function "
                                + why + "; the derivative of a program that calls the library replays the program when "
                                + "it runs, and a replay of this call is not known to answer what the first run "
                                + "answered. Take this gradient when the program runs (Program.vjp_if)")
            continue
        var first = p.ints[p.i_at[k]] if p.i_at[k + 1] > p.i_at[k] else 0
        if (program_node_random(code)
                or op_lifetime(code, p.a_at[k + 1] - p.a_at[k], p.f_at[k + 1] - p.f_at[k], first) == OPL_UNDECLARED):
            raise Error("ValueError: " + what + ": node " + String(k) + " (" + program_op_name(code) + ") draws, writes "
                        + "an operand, carries state or runs a program of its own; beside a call of the library a "
                        + "program is differentiated into a program where every operation answers the same on every "
                        + "replay and changes nothing. Take this gradient when the program runs (Program.vjp_if)")


def _pull_operands(p: OpsProgram) -> List[Int]:
    """The operands a pull of p (`pull_lifted`: its inputs, then its parameters) takes in a program that has p's
    inputs first and p's parameters: the inputs' references, then the parameters'. The caller appends the cotangent."""
    var operands = List[Int](capacity=p.n_in + len(p.params) + 1)
    for k in range(p.n_in):  # small-loop(the program's inputs)
        operands.append(k)
    for j in range(len(p.params)):  # small-loop(the program's parameters)
        operands.append(-(j + 1))
    return operands^


def _pull_put(mut q: OpsProgram, held: OpsProgram, wrt: Int, operands: List[Int]) -> Int:
    """One more node of q: the pull of `held` into its input `wrt`, on `operands` (its inputs, then the cotangent)."""
    var w = pull_words(held, wrt)
    return program_put(q, OPS_PROGRAM_PULL, operands, w[0], w[1])


def _constant(mut q: OpsProgram, count: Int, value: Float32) -> Int:
    """One more node of q: `count` words of `value`, a row (a pull reads its cotangent by its count of words)."""
    var none = List[Int]()
    var dims: List[Int] = [1, count]
    var word: List[Float32] = [value]
    return program_put(q, _FULL, none, dims, word)


def _own_value(p: OpsProgram, mut q: OpsProgram, moved: Int) -> Int:
    """p's own nodes as more nodes of q, whose inputs are p's and then `moved` more: p's output's reference there."""
    for k in range(p.n_nodes()):  # driver-loop: over the program's nodes, once a transform
        var args = List[Int]()
        for j in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(a node's operands)
            var rf = p.args[j]
            args.append(rf + moved if rf >= p.n_in else rf)
        _ = program_copy_node(p, k, q, args)
    var answer = p.outs[0]
    return answer + moved if answer >= p.n_in else answer


comptime _CONCAT = 39
comptime _NARROW = 40


def _joins(held: OpsProgram, asked: List[Int]) -> Bool:
    """Whether the gradients in `asked` are taken by ONE pull (`_pulls`): more than one input is asked and each holds
    numbers along an axis at least (a tensor without an axis is not laid out as a line here: such a program keeps a
    pull an input)."""
    if len(asked) < 2:
        return False
    for j in range(len(asked)):  # small-loop(the asked inputs)
        if held.in_shapes[asked[j]].ndim < 1 or held.in_shapes[asked[j]].count() < 1:
            return False
    return True


def _joined_held(held: OpsProgram, asked: List[Int]) raises -> OpsProgram:
    """`held` (no parameter: `pull_lifted`) with ONE more input z behind its own, a line of the asked inputs' numbers one
    input behind another, and every node that read an asked input reading its piece of z in that input's shape (a
    narrow and a reshape an asked input, before held's own nodes). The asked inputs stay inputs, read by no node. The
    gradient of this program in z is every asked gradient of `held`, by one replay. Once a transform."""
    var q = OpsProgram()
    q.live = held.live
    q.n_in = held.n_in + 1
    q.in_shapes = held.in_shapes.copy()
    q.in_kinds = held.in_kinds.copy()
    var total = 0
    for j in range(len(asked)):  # small-loop(the asked inputs)
        total += held.in_shapes[asked[j]].count()
    var line: List[Int] = [total]
    q.in_shapes.append(ShapeN.of(line))
    q.in_kinds.append(PROGRAM_IN_FLOAT)
    var no_floats = List[Float32]()
    var pieces = List[Int](capacity=len(asked))
    for j in range(len(asked)):  # small-loop(the asked inputs: its piece of z, in its own shape)
        var words: List[Int] = [0, j, 0]
        for i in range(len(asked)):  # small-loop(the pieces' lengths)
            words.append(held.in_shapes[asked[i]].count())
        var line_operand: List[Int] = [held.n_in]
        var piece = program_put(q, _NARROW, line_operand, words, no_floats)
        var laid: List[Int] = [0]
        for a in range(held.in_shapes[asked[j]].ndim):  # small-loop(a shape's axes)
            laid.append(held.in_shapes[asked[j]].d[a])
        var piece_operand: List[Int] = [piece]
        pieces.append(program_put(q, _RESHAPE_N, piece_operand, laid, no_floats))
    var moved = 1 + 2 * len(asked)  # (z, then a narrow and a reshape an asked input, stand before held's nodes)
    for k in range(held.n_nodes()):  # driver-loop: over the held program's nodes, once a transform
        var args = List[Int]()
        for i in range(held.a_at[k], held.a_at[k + 1]):  # small-loop(a node's operands)
            var rf = held.args[i]
            var to = rf + moved if rf >= held.n_in else rf
            for j in range(len(asked)):  # small-loop(the asked inputs)
                if rf == asked[j]:
                    to = pieces[j]
            args.append(to)
        _ = program_copy_node(held, k, q, args)
    var answer = held.outs[0]
    var answered = answer + moved if answer >= held.n_in else answer
    for j in range(len(asked)):  # small-loop(the asked inputs: a program that answers one of them itself)
        if answer == asked[j]:
            answered = pieces[j]
    q.outs.append(answered)
    q.out_shapes = held.out_shapes.copy()
    q.out_ids = held.out_ids.copy()
    return q^


def _pulls(mut q: OpsProgram, held: OpsProgram, asked: List[Int], inputs: List[Int], cotangent: Int) raises -> List[Int]:
    """More nodes of q: the gradient of `held`'s output in each input of `asked`, each in that input's shape, `inputs`
    the references in q of held's inputs and `cotangent` that of the output's cotangent. ONE INPUT: the pull into it.
    SEVERAL (lane w1418, task T2): ONE pull, where a pull an input replayed the program once an input: the asked
    inputs' numbers are joined into a line z (a reshape an input, one concatenation), the pull is of `_joined_held`
    into z, and its answer is cut back (a narrow and a reshape an input). The same gradients: z's pieces are the
    inputs' own numbers, and the held program reads them through a narrow and a reshape, whose adjoints place each
    number's gradient where its number stands."""
    var made = List[Int](capacity=len(asked))
    if not _joins(held, asked):
        var each = inputs.copy()
        each.append(cotangent)
        for j in range(len(asked)):  # small-loop(the asked inputs: one, or those that are not joined)
            made.append(_pull_put(q, held, asked[j], each))
        return made^
    var no_floats = List[Float32]()
    var parts = List[Int](capacity=len(asked))
    for j in range(len(asked)):  # small-loop(the asked inputs: each as a line)
        var flat: List[Int] = [0, held.in_shapes[asked[j]].count()]
        var own: List[Int] = [inputs[asked[j]]]
        parts.append(program_put(q, _RESHAPE_N, own, flat, no_floats))
    var along: List[Int] = [0]
    var z = program_put(q, _CONCAT, parts, along, no_floats)
    var joined = _joined_held(held, asked)
    var operands = inputs.copy()
    operands.append(z)
    operands.append(cotangent)
    var pulled = _pull_put(q, joined, joined.n_in - 1, operands)
    for j in range(len(asked)):  # small-loop(the asked inputs: its piece of the answer, in its own shape)
        var words: List[Int] = [0, j, 0]
        for i in range(len(asked)):  # small-loop(the pieces' lengths)
            words.append(held.in_shapes[asked[i]].count())
        var whole: List[Int] = [pulled]
        var piece = program_put(q, _NARROW, whole, words, no_floats)
        var laid: List[Int] = [0]
        for a in range(held.in_shapes[asked[j]].ndim):  # small-loop(a shape's axes)
            laid.append(held.in_shapes[asked[j]].d[a])
        var piece_operand: List[Int] = [piece]
        made.append(program_put(q, _RESHAPE_N, piece_operand, laid, no_floats))
    return made^


def _valued(held: OpsProgram, asked: List[Int]) -> Bool:
    """Whether `_pulls_with_value` can answer held's value beside its gradients by one pull: the line it cuts holds
    fewer words than the node's first word can say, and the asked inputs are one, or several that join (`_joins`)."""
    if (held.out_shapes[0].ndim < 1 or held.out_shapes[0].count() < 1
            or held.out_shapes[0].count() >= PULL_UNITS_BASE - 1):
        return False
    for j in range(len(asked)):  # small-loop(the asked inputs: each is cut from a line, so each has an axis)
        if held.in_shapes[asked[j]].ndim < 1 or held.in_shapes[asked[j]].count() < 1:
            return False
    return len(asked) >= 1


def _pulls_with_value(
    mut q: OpsProgram, held: OpsProgram, asked: List[Int], inputs: List[Int], cotangent: Int,
) raises -> List[Int]:
    """More nodes of q (lane w1439; lane w1418's task T11, first half): held's VALUE, in its own shape, and then the
    gradient of held's output in each input of `asked`, each in that input's shape, BY ONE PULL that answers the value
    too (autograd/program_pull.mojo `pull_value_of`): one line, the output's words and then the gradients', cut here
    by a narrow and a reshape a part. The replay that the pull makes is the value's forward: the program runs once
    where its own nodes (`_own_value`) ran it once more. One asked input: the pull of `held` into it; several: the
    pull of `_joined_held` into their line, as `_pulls`. The caller has asked `_valued`."""
    var no_floats = List[Float32]()
    var m = held.out_shapes[0].count()
    var lengths: List[Int] = [m]
    for j in range(len(asked)):  # small-loop(the asked inputs)
        lengths.append(held.in_shapes[asked[j]].count())
    var line = -1
    if len(asked) == 1:
        var each = inputs.copy()
        each.append(cotangent)
        var w = pull_words(held, asked[0], 0, m)
        line = program_put(q, OPS_PROGRAM_PULL, each, w[0], w[1])
    else:
        var parts = List[Int](capacity=len(asked))
        for j in range(len(asked)):  # small-loop(the asked inputs: each as a line)
            var flat: List[Int] = [0, held.in_shapes[asked[j]].count()]
            var own: List[Int] = [inputs[asked[j]]]
            parts.append(program_put(q, _RESHAPE_N, own, flat, no_floats))
        var along: List[Int] = [0]
        var z = program_put(q, _CONCAT, parts, along, no_floats)
        var joined = _joined_held(held, asked)
        var operands = inputs.copy()
        operands.append(z)
        operands.append(cotangent)
        var w = pull_words(joined, joined.n_in - 1, 0, m)
        line = program_put(q, OPS_PROGRAM_PULL, operands, w[0], w[1])
    var made = List[Int](capacity=len(asked) + 1)
    for j in range(len(lengths)):  # small-loop(the line's parts: the value, then a gradient an asked input)
        var words: List[Int] = [0, j, 0]
        for i in range(len(lengths)):  # small-loop(the parts' lengths)
            words.append(lengths[i])
        var whole: List[Int] = [line]
        var piece = program_put(q, _NARROW, whole, words, no_floats)
        var like = held.out_shapes[0]
        if j > 0:
            like = held.in_shapes[asked[j - 1]]
        var laid: List[Int] = [0]
        for a in range(like.ndim):  # small-loop(a shape's axes)
            laid.append(like.d[a])
        var piece_operand: List[Int] = [piece]
        made.append(program_put(q, _RESHAPE_N, piece_operand, laid, no_floats))
    return made^


def _contracted_pulls(held: OpsProgram, asked: List[Int], out_shape: ShapeN, with_shapes: List[ShapeN],
                      valued: Bool = False) raises -> OpsProgram:
    """The program of (held's inputs, u of `out_shape`, one tensor w_a of `with_shapes[a]` an asked input) that answers
    ONE number, the sum over the asked inputs of sum(PULL[held, asked_a](inputs, u) * w_a): the contraction both
    second passes differentiate (`_contracted` above, in pulls). The terms are added in the asked inputs' order.
    `valued` (lane w1453; lane w1439's K1b; the caller has asked `_valued`): the program answers ONE LINE, the words of
    held's VALUE and then that number: its pulls are the one pull that answers the value too (`_pulls_with_value`), so
    the replay that pull makes is the value's forward, and a pull of this program that answers ITS value
    (`_jvp_by_pull`) hands held's value on without running held again. The value's words are a function of held's
    inputs alone: they do not move with u or with a w_a."""
    var m = held.n_in
    var q = OpsProgram()
    q.n_in = m + 1 + len(asked)
    q.in_shapes = held.in_shapes.copy()
    q.in_kinds = held.in_kinds.copy()
    q.in_shapes.append(out_shape)
    q.in_kinds.append(PROGRAM_IN_FLOAT)
    for j in range(len(asked)):  # small-loop(the asked inputs)
        q.in_shapes.append(with_shapes[j])
        q.in_kinds.append(PROGRAM_IN_FLOAT)
    var operands = List[Int](capacity=m)
    for k in range(m):  # small-loop(the held program's inputs; u is the input behind them)
        operands.append(k)
    var none = List[Int]()
    var no_floats = List[Float32]()
    var every: List[Int] = [-1]
    var total = -1
    var pulls = List[Int]()
    var value = -1
    if valued:
        var both_parts = _pulls_with_value(q, held, asked, operands, m)
        value = both_parts[0]
        for j in range(len(asked)):  # small-loop(the asked inputs)
            pulls.append(both_parts[j + 1])
    else:
        pulls = _pulls(q, held, asked, operands, m)  # (lane w1418, T2: one pull where several inputs are asked)
    for j in range(len(asked)):  # small-loop(the asked inputs)
        var pulled = pulls[j]
        var pair: List[Int] = [pulled, m + 1 + j]
        var product = program_put(q, _MUL, pair, none, no_floats)
        var one: List[Int] = [product]
        var summed = program_put(q, _SUM, one, every, no_floats)
        if total < 0:
            total = summed
        else:
            var both: List[Int] = [total, summed]
            total = program_put(q, _ADD, both, none, no_floats)
    if valued:
        # the line [held's value | the contraction]: two reshapes and one concatenation
        var words = held.out_shapes[0].count()
        var flat_value: List[Int] = [0, words]
        var value_operand: List[Int] = [value]
        var value_line = program_put(q, _RESHAPE_N, value_operand, flat_value, no_floats)
        var flat_total: List[Int] = [0, 1]
        var total_operand: List[Int] = [total]
        var total_line = program_put(q, _RESHAPE_N, total_operand, flat_total, no_floats)
        var parts: List[Int] = [value_line, total_line]
        var along: List[Int] = [0]
        var line_dims: List[Int] = [words + 1]
        var joined_line = program_put(q, _CONCAT, parts, along, no_floats)  # (a local first: the put and the append both change q)
        q.outs.append(joined_line)
        q.out_shapes.append(ShapeN.of(line_dims))
        return q^
    q.outs.append(total)
    q.out_shapes.append(ShapeN.matrix(1, 1))
    return q^


def _vjp_by_pull(p: OpsProgram, asked: List[Int], with_value: Bool, what: String) raises -> OpsProgram:
    """`program_vjp` of a program that calls the library (the note above)."""
    _pull_admit(p, asked, what)
    var held = pull_lifted(p)
    var q = program_like(p)
    q.n_in = p.n_in + 1
    q.in_shapes = p.in_shapes.copy()
    q.in_kinds = p.in_kinds.copy()
    q.in_shapes.append(p.out_shapes[0])
    q.in_kinds.append(PROGRAM_IN_FLOAT)
    if with_value and _valued(held, asked):
        # lane w1439 (lane w1418's T11): the value and the gradients by ONE pull, whose replay is the value's forward
        var both = _pulls_with_value(q, held, asked, _pull_operands(p), p.n_in)
        q.outs.append(both[0])
        q.out_shapes.append(p.out_shapes[0])
        for j in range(len(asked)):  # small-loop(the asked inputs)
            q.outs.append(both[j + 1])
            q.out_shapes.append(p.in_shapes[asked[j]])
        return q^
    if with_value:
        var own_answer = _own_value(p, q, 1)  # (a local first: as above)
        q.outs.append(own_answer)
        q.out_shapes.append(p.out_shapes[0])
    # (the cotangent: the one input behind p's own. Lane w1418, T2: one pull where several inputs are asked)
    var pulls = _pulls(q, held, asked, _pull_operands(p), p.n_in)
    for j in range(len(asked)):  # small-loop(the asked inputs)
        q.outs.append(pulls[j])
        q.out_shapes.append(p.in_shapes[asked[j]])
    return q^


def _grad_by_pull(p: OpsProgram, asked: List[Int], what: String) raises -> OpsProgram:
    """`program_grad` of a program that calls the library (the note above)."""
    _pull_admit(p, asked, what)
    if p.out_shapes[0].count() != 1:
        raise Error("ValueError: " + what + ": the program answers " + String(p.out_shapes[0].count()) + " numbers; "
                    + "a gradient is of one number (the derivative of every number is Program.jacrev or Program.jacfwd)")
    var held = pull_lifted(p)
    var q = program_like(p)
    q.n_in = p.n_in
    q.in_shapes = p.in_shapes.copy()
    q.in_kinds = p.in_kinds.copy()
    var operands = _pull_operands(p)
    var seed = _constant(q, 1, Float32(1.0))
    var pulls = _pulls(q, held, asked, operands, seed)  # (lane w1418, T2: one pull where several inputs are asked)
    for j in range(len(asked)):  # small-loop(the asked inputs)
        q.outs.append(pulls[j])
        q.out_shapes.append(p.in_shapes[asked[j]])
    return q^


def _jvp_by_pull(p: OpsProgram, asked: List[Int], with_value: Bool, what: String) raises -> OpsProgram:
    """`program_jvp` of a program that calls the library (the note above): the pull, in the cotangent, of the contracted
    pulls. The cotangent the inner pulls read is a node of zeros (the pull is linear in it: its value is no part of
    the answer)."""
    _pull_admit(p, asked, what)
    var held = pull_lifted(p)
    var tangents = List[ShapeN]()
    for j in range(len(asked)):  # small-loop(the asked inputs)
        tangents.append(p.in_shapes[asked[j]])
    var n = p.n_in
    var a = len(asked)
    var q = program_like(p)
    q.n_in = n + a
    q.in_shapes = p.in_shapes.copy()
    q.in_kinds = p.in_kinds.copy()
    for j in range(a):  # small-loop(the asked inputs)
        q.in_shapes.append(p.in_shapes[asked[j]])
        q.in_kinds.append(PROGRAM_IN_FLOAT)
    if with_value and _valued(held, asked):
        # lane w1453 (lane w1439's K1b): THE VALUE AND THE PRODUCT BY ONE FORWARD OF p. The inner program answers the
        # line L = [p's value, m words | c], c = sum_a <PULL_a(inputs, u), w_a> = <u, sum_a J_a w_a> (`_contracted_pulls`
        # with `valued`), and the outer pull, in u, is the form that answers ITS value: [L | dL'ones/du]. BY HAND: the
        # value's words are held's output, a function of held's inputs alone, so d(value)/du = 0, and dc/du = sum_a J_a w_a
        # whatever u is (c is linear in u): with a cotangent of ONES on L the gradient in u is 0 + 1 * sum_a J_a w_a, the
        # product. A cotangent of ones is one constant node (zeros on the value's words would need two and a
        # concatenation, and multiply the same zero derivative). The replay the inner pull makes is the value's one
        # forward, where `_own_value` ran p's nodes once more. The recorded pull walks the values on the way to u alone
        # (autograd/ops_api.mojo `_pull_run`: `asked_flags`), so nothing is pulled through the value's own graph.
        var m = p.out_shapes[0].count()
        var valued_inner = _contracted_pulls(held, asked, p.out_shapes[0], tangents, True)
        var valued_operands = _pull_operands(p)
        valued_operands.append(_constant(q, m, Float32(0.0)))
        for j in range(a):  # small-loop(the asked inputs' tangents)
            valued_operands.append(n + j)
        valued_operands.append(_constant(q, m + 1, Float32(1.0)))
        var w = pull_words(valued_inner, held.n_in, 0, m + 1)
        var line = program_put(q, OPS_PROGRAM_PULL, valued_operands, w[0], w[1])
        var no_floats = List[Float32]()
        var laid: List[Int] = [0]
        for e in range(p.out_shapes[0].ndim):  # small-loop(a shape's axes)
            laid.append(p.out_shapes[0].d[e])
        var whole: List[Int] = [line]
        # the line's three parts: p's value (m words), the contraction (one word, read by nobody), the product (m words)
        var first_words: List[Int] = [0, 0, 0, m, 1, m]
        var value_piece: List[Int] = [program_put(q, _NARROW, whole, first_words, no_floats)]
        var value_shaped = program_put(q, _RESHAPE_N, value_piece, laid, no_floats)  # (a local first: as above)
        q.outs.append(value_shaped)
        q.out_shapes.append(p.out_shapes[0])
        var last_words: List[Int] = [0, 2, 0, m, 1, m]
        var product_piece: List[Int] = [program_put(q, _NARROW, whole, last_words, no_floats)]
        var product_shaped = program_put(q, _RESHAPE_N, product_piece, laid, no_floats)
        q.outs.append(product_shaped)
        q.out_shapes.append(p.out_shapes[0])
        return q^
    var inner = _contracted_pulls(held, asked, p.out_shapes[0], tangents)
    if with_value:
        var own_answer = _own_value(p, q, a)  # (a local first: as above)
        q.outs.append(own_answer)
        q.out_shapes.append(p.out_shapes[0])
    var operands = _pull_operands(p)
    operands.append(_constant(q, p.out_shapes[0].count(), Float32(0.0)))
    for j in range(a):  # small-loop(the asked inputs' tangents)
        operands.append(n + j)
    operands.append(_constant(q, 1, Float32(1.0)))
    # the cotangent is the inner program's input behind p's inputs and parameters
    var pushed = _pull_put(q, inner, held.n_in, operands)  # (a local first: as above)
    q.outs.append(pushed)
    q.out_shapes.append(p.out_shapes[0])
    return q^


def _second_by_pull(p: OpsProgram, asked: List[Int], firsts: List[Int], what: String) raises -> OpsProgram:
    """`program_second` of a program that calls the library (the note above): the pull, in the inputs `asked`, of the
    contracted pulls in the inputs `firsts` (lane w1446: lists, where `program_hvp_form` had one input of each; one
    input of each writes the nodes it wrote: the constant, then the one pull)."""
    var both = asked.copy()
    for j in range(len(firsts)):  # small-loop(the inputs pulled first)
        var named = False
        for e in range(len(both)):  # small-loop(the inputs named so far)
            named = named or both[e] == firsts[j]
        if not named:
            both.append(firsts[j])
    _pull_admit(p, both, what)
    var held = pull_lifted(p)
    var with_w = List[ShapeN]()
    for j in range(len(firsts)):  # small-loop(the inputs pulled first)
        with_w.append(p.in_shapes[firsts[j]])
    var inner = _contracted_pulls(held, firsts, p.out_shapes[0], with_w)
    var n = p.n_in
    var q = program_like(p)
    q.n_in = n + 1 + len(firsts)
    q.in_shapes = p.in_shapes.copy()
    q.in_kinds = p.in_kinds.copy()
    q.in_shapes.append(p.out_shapes[0])
    q.in_kinds.append(PROGRAM_IN_FLOAT)
    for j in range(len(firsts)):  # small-loop(the inputs pulled first)
        q.in_shapes.append(p.in_shapes[firsts[j]])
        q.in_kinds.append(PROGRAM_IN_FLOAT)
    var operands = _pull_operands(p)
    operands.append(n)  # u
    for j in range(len(firsts)):  # small-loop(the inputs pulled first: w)
        operands.append(n + 1 + j)
    var seed = _constant(q, 1, Float32(1.0))
    # (the asked inputs are inner's first inputs, at their own numbers: inner takes p's inputs, p's parameters, u, w)
    var pulls = _pulls(q, inner, asked, operands, seed)
    for j in range(len(asked)):  # small-loop(the asked inputs)
        q.outs.append(pulls[j])
        q.out_shapes.append(p.in_shapes[asked[j]])
    return q^


def program_vjp(p: OpsProgram, argnums: List[Int], with_value: Bool, what: String) raises -> OpsProgram:
    """THE PULLBACK (the module note): the program of (p's inputs, u) that answers [p's output when `with_value`,] then
    J^T u in each input of `argnums` (none named: every input), u a cotangent of the output's shape."""
    var asked = _argnums(p, argnums, what)
    if _calls(p):  # lane w1418: a program that calls the library (one walk of its nodes a transform)
        return _vjp_by_pull(p, asked, with_value, what)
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
    if _calls(p):  # lane w1418: a program that calls the library (one walk of its nodes a transform)
        return _grad_by_pull(p, asked, what)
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


def program_jvp(p: OpsProgram, argnums: List[Int], what: String, with_value: Bool = True) raises -> OpsProgram:
    """THE PUSHFORWARD, BY TRANSPOSITION (the module note): the program of (p's inputs, a tangent an input of `argnums`,
    in their order) that answers p's output (where `with_value`; lane w1418: the Jacobian by columns asks J t alone,
    and a program that calls the library would run its forward once more for a value nobody reads) and J t, of the
    output's shape."""
    var asked = _argnums(p, argnums, what)
    if _calls(p):  # lane w1418: a program that calls the library (one walk of its nodes a transform)
        return _jvp_by_pull(p, asked, with_value, what)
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
    if not with_value:
        var alone: List[Int] = [tangent_out]
        var alone_shapes: List[ShapeN] = [p.out_shapes[0]]
        return _written(p, r, in_shapes, alone, alone_shapes)
    var outs: List[Int] = [r.answer, tangent_out]
    var out_shapes: List[ShapeN] = [p.out_shapes[0], p.out_shapes[0]]
    return _written(p, r, in_shapes, outs, out_shapes)


def program_hvp_form(p: OpsProgram, argnum: Int, what: String, first: Int = -1) raises -> OpsProgram:
    """THE SECOND-ORDER FORM (the module note): the program of (p's inputs, u of the output's shape, w of input
    `first`'s shape) that answers, in input `argnum`'s shape, the gradient in input `argnum` of sum((J_first^T u) * w):
    (sum_i u_i d2 output_i / d first d argnum) w. `first` -1: `argnum` itself ((sum_i u_i Hessian(output_i)) w).
    Mapped over the bases of w and of u it is a block of the Hessian (autograd/program_transforms.mojo). It is
    `program_second` of one input of each."""
    var one: List[Int] = [argnum]
    var other: List[Int] = [argnum if first < 0 else first]
    return program_second(p, one, other, what)


def program_second(
    p: OpsProgram, argnums: List[Int], firsts: List[Int], what: String, by_pull: Bool = False,
) raises -> OpsProgram:
    """THE SECOND-ORDER FORM OF SEVERAL INPUTS (lane w1446, 2027-01-01; `program_hvp_form` was this for one input of each,
    and is now one call of it: the same statements in the same order, so the same nodes): the program of (p's inputs, u of
    the output's shape, one w_f of input f's shape for each input f of `firsts`, in their order) that answers, for each
    input a of `argnums`, in a's shape, the gradient in a of the ONE number sum_f sum((J_f^T u) * w_f). With p a loss
    whose weights are inputs, u = 1 and w the direction of a step, that is the product of the loss's second derivative
    with the direction, in the weights and in every other tensor the loss reads, by one program: what the transpose of
    a fit's step asks (autograd/program_fit_back.mojo). An input none of the pulls moves with answers zeros. `by_pull`:
    the form in pulls for a program that calls nothing too (one whose operations the reverse pass has no rule for in
    nodes is differentiated when it runs, as autograd/network_fit.mojo `network_pullback` takes a first derivative)."""
    var asked = _argnums(p, argnums, what)
    var pulled_in = _argnums(p, firsts, what)
    if by_pull or _calls(p):  # lane w1418: a program that calls the library (one walk of its nodes a transform)
        return _second_by_pull(p, asked, pulled_in, what)
    var extra: List[ShapeN] = [p.out_shapes[0]]
    for j in range(len(pulled_in)):  # small-loop(the inputs pulled first)
        extra.append(p.in_shapes[pulled_in[j]])
    var r = _read(p, extra, what)
    var n_in = p.n_in
    r.idle_but(pulled_in)
    var answer = r.answer
    var pulled = _back(r, answer, n_in)
    var total = _contracted(r, pulled, pulled_in, n_in + 1)
    var seconds = List[Int](length=len(asked), fill=-1)
    if total >= 0:
        r.absorb()
        r.idle_but(asked)
        var seed = r.b.filled(1, 1, Float32(1.0))
        var back = _back(r, total, seed)
        for j in range(len(asked)):  # small-loop(the asked inputs)
            seconds[j] = back[asked[j]]
    var in_shapes = p.in_shapes.copy()
    in_shapes.append(p.out_shapes[0])
    for j in range(len(pulled_in)):  # small-loop(the inputs pulled first)
        in_shapes.append(p.in_shapes[pulled_in[j]])
    var outs = List[Int]()
    var out_shapes = List[ShapeN]()
    for j in range(len(asked)):  # small-loop(the asked inputs)
        var like = r.b.shape(asked[j])
        var made = _shaped(r, seconds[j], like, p.in_shapes[asked[j]])
        outs.append(made)
        out_shapes.append(p.in_shapes[asked[j]])
    return _written(p, r, in_shapes, outs, out_shapes)
