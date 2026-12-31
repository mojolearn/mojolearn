# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A chain of elementwise steps as one launch, COUNTED (lane w1176; ~/mojolearn-evidence/w1176/fusion.md).

The two experiments this file is the check of are build defines, default off (AGENTS.md "Experiments"):
  -D MOJOLEARN_GRAPH_CHAIN_FUSION=1    the graph passes make a run of elementwise operations one node (`chain`)
  -D MOJOLEARN_GRAPH_DEFAULT_PASSES=1  a program's default run and a fit's step read the graph passes' description
A verify lane cannot ask for a build define, so the COUNTS are checked here, in a program compiled with or without them:
`tools/ops/native_testsuite.sh one <column> -D MOJOLEARN_GRAPH_CHAIN_FUSION=1 -D MOJOLEARN_GRAPH_DEFAULT_PASSES=1
autograd_chain_fusion`. The check holds in BOTH builds and says which it is:

  every case, either build   the program's default run answers the eager session's words, word for word (the eager
                             session never fuses: it is the unfused reference), twice
  without the defines        the passes take out the repeated operation of case 4 and no other operation of these programs,
                             and a run makes one launch an operation left
  with both defines          the passes leave the stated number of nodes and the second run makes the stated launches

The cases (values by hand in src/core/schema/verify_lanes.d/optimizer_w1176.json, the same programs):
  0  a = 2 x, b = a + w (w a row), c = relu(b), d = c c, y = d - x on (2, 2): five steps, one chain, ONE launch
  1  a = c - x (c one number, x a row of three), b = relu(a): the chain is led by its other operand, ONE launch
  2  a = relu(x) (a row), b = a + m (m of two rows), c = 2 b: one chain whose one launch does not serve the shapes: its
     three steps run one by one, THREE launches
  3  e = x expanded to 87 rows of six, b = e + e, c = relu(b), d = c / 2: 522 words (a device's four-element form, the
     last two words on the scalar body); the launches are not counted (the expansion's are its own)
  4  a = relu(x), b = relu(x), y = a + 2 b at x = (1, -3): (3, 0). b is a: three launches of four where the default run merges (MOJOLEARN_GRAPH_RUN_DUPLICATES), four without; with
     both defines the scale and the addition are a chain (a has two readers and stays): two
  5  a = relu(x), b = relu(x), y = the mean squared error of a against b: 0. One operation reads both: they stay two (a
     loss of one storage against itself would copy it first: a launch more); the loss's own launches are not counted
  6  a = relu(x), c = 2 a, d = relu(c), b = relu(x), y = d + b at x = (1, -3): a = (1, 0), c = d = (2, 0), y = (3, 0).
     a's storage is handed back behind c, two operations before b: making b a would hold a across d, storage the captured
     run did not hold there, so BOTH are computed (lane w1200, autograd/program_optimize.mojo `_merge_equal`, THE LIFETIME
     RULE): five operations of five in every build's default; with both defines b and one chain (a, c, d, y): two

A fit's step (test_step_description; the two programs of identity.w1176.fit-*): the weights by hand, exact in float32, in
every build, and which description is kept for the step (none without both defines).
  0  a = 2 x, b = a + c, h = relu(b), s = sum(h w) at x = (1, -3), c = (0.5, 0.5), w = (1, 1), rate 0.5, three fits:
     w trained: h = (2.5, 0) = ds/dw, w = (-0.25, 1); a, b, h are one chain: three operations kept.
     c trained: ds/dc = (w0, 0) = (-0.25, 0), c = (0.625, 0.5); b is on the gradient's way now: nothing to rewrite, and
     the description made for w is gone.
     w trained: h = (2.625, 0), w = (-0.25 - 1.3125, 1) = (-1.5625, 1); its description is made again.
  1  s = sum(relu(2 (x w))) at x = (1, 2), w = (1, 1), rate 0.25: ds/dw = 2 x, w = (0.5, 0); both maps are on the
     gradient's way: nothing is rewritten.
  2  s = sum((relu(x) + relu(x)) w) at x = (1, -3), w = (1, 1), rate 0.5: h = (2, 0) = ds/dw, w = (0, 1); the second relu
     is the first in EVERY build: four operations of five kept (three with the chain).
  3  s = sum(2 z + 2 z), z = x w, at x = (1, 2), w = (1, 1), rate 0.25: ds/dw = 4 x = (4, 8), w = (0, -1); the two equal
     scales are on the gradient's way: they stay two.
     WITH THE CHAIN'S BACKWARD, worked from the rule as written (lane w1218 settled the two lanes' counts; autograd/
     program_optimize.mojo `_chain_order_kept`: a chain that ends at node j takes a next step only if no operand of
     its steps that a gradient flows to has a reader after j). Nodes: 0 z, 1 a = 2 z, 2 b = 2 z, 3 c = a + b, 4 s.
       node 3 asks a's chain (ends at 1; its operand z flows; z's last reader so far is node 2 > 1): REFUSED;
       node 3 asks b's chain (ends at 2; z's last reader so far is node 2, not after 2): JOINED: the chain (b, c);
       node 4 (with the reduction's define) asks that chain (ends at 3; operands a: last reader 3; z: last reader 2): JOINED.
     So 4 operations (z, a, the chain, s), 3 with the reduction. z's gradient is b's term then a's in the captured step
     (last reader first) and the chain's term then a's here: the same two words added in the same order.

THE DEFAULT, in every build (no experiment): a repeated operation is computed once in the part of a fit's step no
gradient reaches. -D MOJOLEARN_GRAPH_DUPLICATES_OFF=1 and -D MOJOLEARN_GRAPH_STEP_DESCRIPTION_OFF=1 end it; the check
holds with them too. SINCE LANE w1223's JUDGMENT the default RUN and the fit's step read every graph pass's description
(-D MOJOLEARN_GRAPH_DEFAULT_PASSES_OFF=1 ends that; -D MOJOLEARN_GRAPH_RUN_DUPLICATES_OFF=1 ends the run's merge where
the passes are off): of these programs the passes without the chains rewrite case 4's repeat and nothing else, so a
default build's counts are the `once` ones. "with both defines" above now reads "with the chain's define": the chains
are the one part that is still an experiment (the Apple shader: autograd/program_optimize.mojo GRAPH_CHAIN_FUSION).
SINCE LANE w1251's JUDGMENT THE CHAINS ARE THE DEFAULT TOO (and the chain's backward and reduction): "with the chain's
define" above reads "in the default build", the off switches are -D MOJOLEARN_GRAPH_CHAIN_FUSION_OFF=1,
_CHAIN_BACKWARD_OFF, _CHAIN_FOLD_OFF, and the check reads the product's own switches. A build that holds no kernel of
the chain (an Apple GPU build by default; any target with -D MOJOLEARN_GRAPH_CHAIN_KERNEL_OFF=1) forms the same nodes and
makes the steps' launches: the `once` counts.
"""
from std.sys.compile import is_defined
from autograd.ops_api import OpsSession
from autograd.optimizer_requests import OpsOptimizerRequest
from autograd.program_kept import keep_training, program_place_fixed
from autograd.program_optimize import program_optimize
from autograd.program_optimize import GRAPH_CHAIN_FUSION, GRAPH_CHAIN_BACKWARD, GRAPH_CHAIN_FOLD  # lane w1251
from autograd.chain_rule import CHAIN_KERNEL  # lane w1251
from autograd.program_runtime import train_program_control
from autograd.rankn import ShapeN
from core.cast_in import CastIn
from sequence.exec_trait import Exec
from sequence.ops import FP
from checks.native_tests.ops_higher_common import tensor, op1, op2, scale, total, loss, values, same_words
from checks.native_tests.core_ops_common import dims2, opi
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, check_cases_serial, require


comptime CHAIN_FUSION_CASES = 7
comptime STEP_CASES = 4
#: the passes form chains (what `optimize=True` reports); and the default run reads them (what its description shows).
#: Lane w1251: the chains are the DEFAULT now, so the flags are the product's own switches, never a raw define: the pass
#: (autograd/program_optimize.mojo GRAPH_CHAIN_FUSION, the same on every library) decides the NODES a description holds;
#: whether the build holds the chain's kernels (autograd/chain_rule.mojo CHAIN_KERNEL, per target) decides the LAUNCHES
#: a chain node makes: one, or its steps' (an Apple GPU build, until its run).
comptime _CHAINS = GRAPH_CHAIN_FUSION
comptime _KERNEL = CHAIN_KERNEL
#: (lane w1223: the default run and a fit's step read the passes' description BY DEFAULT)
comptime _PASSES = not is_defined["MOJOLEARN_GRAPH_DEFAULT_PASSES_OFF"]()
comptime _FUSED = _CHAINS and _PASSES
#: lane w1199: a training step's chain may hold steps a gradient flows through; a chain may end in a sum or a mean
#: (the planner's switches: what a step's DESCRIPTION holds, with or without the kernels)
comptime _THROUGH = _FUSED and GRAPH_CHAIN_BACKWARD
comptime _FOLDS = _CHAINS and GRAPH_CHAIN_FOLD
#: a fit's step computes a repeated operation once (no experiment: every build but one with the define that ends it)
comptime _ONCE = _PASSES or not is_defined["MOJOLEARN_GRAPH_DUPLICATES_OFF"]()
#: the default RUN computes a repeated operation once: the default since lane w1223's judgment
#: (autograd/program_kept.mojo GRAPH_RUN_DUPLICATES; -D MOJOLEARN_GRAPH_RUN_DUPLICATES_OFF=1 ends it)
comptime _RUN_ONCE = _PASSES or not is_defined["MOJOLEARN_GRAPH_RUN_DUPLICATES_OFF"]()
#: a fit's step reads the description kept for it
comptime _KEPT = _ONCE and not is_defined["MOJOLEARN_GRAPH_STEP_DESCRIPTION_OFF"]()

comptime _MATMUL = 1
comptime _ADD = 2
comptime _SUB = 3
comptime _MUL = 4
comptime _RELU = 6
comptime _MSE = 24
comptime _EXPAND = 71


@fieldwise_init
struct ChainCase(Movable):
    var x: Int
    var y: Int
    var x_dims: List[Int]
    var y_dims: List[Int]
    #: the operations as captured; the nodes the passes leave with both defines; the second run's launches with both
    #: defines (-1: not counted)
    var captured: Int
    var left: Int
    var launches: Int
    #: the operations left where a repeated one is computed once and nothing else is rewritten (every build's default)
    var once: Int


def _input(which: Int) -> List[Float32]:
    """The run's input of case `which` (the capture's too, so the eager session's answer is the reference)."""
    if which == 0:
        var a: List[Float32] = [1.0, -2.0, 3.0, 0.25]
        return a^
    if which == 1:
        var b: List[Float32] = [4.0, 12.0, 10.0]
        return b^
    if which == 2 or which == 4 or which == 5 or which == 6:
        var c: List[Float32] = [1.0, -3.0]
        return c^
    var d: List[Float32] = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0]
    return d^


def _build[E: Exec & Movable & Deinitable](mut s: OpsSession[E], which: Int, data: List[Float32]) raises -> ChainCase:
    if which == 0:
        var x = tensor(s, data, dims2(2, 2))
        var row: List[Float32] = [0.5, -0.5]
        var w = tensor(s, row, dims2(1, 2))
        var c = op1(s, _RELU, op2(s, _ADD, scale(s, x, 2.0), w))
        var y = op2(s, _SUB, op2(s, _MUL, c, c), x)
        return ChainCase(x, y, dims2(2, 2), dims2(2, 2), 5, 1, 1, 5)
    if which == 1:
        var x = tensor(s, data, dims2(1, 3))
        var ten: List[Float32] = [10.0]
        var c = tensor(s, ten, dims2(1, 1))
        var y = op1(s, _RELU, op2(s, _SUB, c, x))
        return ChainCase(x, y, dims2(1, 3), dims2(1, 3), 2, 1, 1, 2)
    if which == 2:
        var x = tensor(s, data, dims2(1, 2))
        var rows: List[Float32] = [10.0, 20.0, 30.0, 40.0]
        var m = tensor(s, rows, dims2(2, 2))
        var y = scale(s, op2(s, _ADD, op1(s, _RELU, x), m), 2.0)
        return ChainCase(x, y, dims2(1, 2), dims2(2, 2), 3, 1, 3, 3)
    if which == 4:
        var x = tensor(s, data, dims2(1, 2))
        var a = op1(s, _RELU, x)
        var b = op1(s, _RELU, x)
        var y = op2(s, _ADD, a, scale(s, b, 2.0))
        return ChainCase(x, y, dims2(1, 2), dims2(1, 2), 4, 2, 2, 3)
    if which == 5:
        var x = tensor(s, data, dims2(1, 2))
        var a = op1(s, _RELU, x)
        var b = op1(s, _RELU, x)
        var y = loss(s, _MSE, a, b)
        return ChainCase(x, y, dims2(1, 2), dims2(1, 1), 3, 3, -1, 3)
    if which == 6:
        var x = tensor(s, data, dims2(1, 2))
        var a = op1(s, _RELU, x)
        var d = op1(s, _RELU, scale(s, a, 2.0))
        var b = op1(s, _RELU, x)
        var y = op2(s, _ADD, d, b)
        return ChainCase(x, y, dims2(1, 2), dims2(1, 2), 5, 2, 2, 5)
    var x = tensor(s, data, dims2(1, 6))
    var one: List[Int] = [x]
    var e = opi(s, _EXPAND, one, dims2(87, 6), List[Float32]())
    var y = scale(s, op1(s, _RELU, op2(s, _ADD, e, e)), 0.5)
    return ChainCase(x, y, dims2(1, 6), dims2(87, 6), 4, 2, -1, 4)


def _count(dims: List[Int]) -> Int:
    var n = 1
    for d in dims:
        n *= d
    return n


def _run[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], pid: Int, data: List[Float32], x_dims: List[Int], y_dims: List[Int],
) raises -> List[Float32]:
    var srcs = List[CastIn]()
    srcs.append(CastIn.f32_c(Int(data.unsafe_ptr()), x_dims[0], x_dims[1]))
    var answer = List[Float32](length=_count(y_dims), fill=Float32(-7.5))
    var dsts = List[FP]()
    dsts.append(FP(unsafe_from_address=Int(answer.unsafe_ptr())))
    s.run_program(pid, srcs, dsts)
    _ = len(data)
    return answer^


def run_chain_fusion_case[E: Exec & Movable & Deinitable](mut s: OpsSession[E], which: Int) raises:
    require(which >= 0 and which < CHAIN_FUSION_CASES, "unknown chain case")
    var label = "chain case " + String(which)
    var data = _input(which)
    var built = _build(s, which, data)
    var eager = values(s, built.y, built.y_dims)
    var ins: List[Int] = [built.x]
    var outs: List[Int] = [built.y]
    var pid = s.capture(ins, outs)
    var p = s.program(pid)
    require(p.n_nodes() == built.captured, label + ": the captured program holds " + String(p.n_nodes())
            + " operations, expected " + String(built.captured))
    # what the graph passes leave (Program.inspect(optimize=True)'s count)
    var left = program_optimize(p, True).program.n_nodes()
    var want_left = built.left if _CHAINS else built.once
    require(left == want_left, label + ": the passes leave " + String(left) + " nodes, expected " + String(want_left)
            + (" (built with the chain's define)" if _CHAINS else " (built without the chain's define)"))
    s.reset()
    # the default run, as a Program's `run` makes it: the placement (and, with the define, the passes' description) is
    # made at the first run
    program_place_fixed(s, s._program_index(pid))
    var first = _run(s, pid, data, built.x_dims, built.y_dims)
    s.ex.execution_profile_begin()
    var second = _run(s, pid, data, built.x_dims, built.y_dims)
    var counted = s.ex.execution_profile_end()
    same_words(first, eager, label + ": the program's run differs from the eager session")
    same_words(second, first, label + ": a second run differs")
    if built.launches >= 0:
        var launches = 0
        for k in range(len(counted.calls)):
            launches += counted.calls[k]
        # without the defines: one launch an operation (each of these operations is one launch; none allocates at a
        # second run)
        # (lane w1251: in a build that forms chains and holds no kernel of theirs a chain node runs its steps, one
        # launch each: the `once` count, which is every case's count of operations behind the other passes)
        var want = built.launches if (_FUSED and _KERNEL) else (built.once if _RUN_ONCE else built.captured)
        require(launches == want, label + ": the second run made " + String(launches) + " launches, expected "
                + String(want))


def _step_nodes[E: Exec & Movable & Deinitable](s: OpsSession[E], pid: Int) raises -> Int:
    """How many operations the kept description of a fit's step holds; 0 where none is kept (the fit runs the program as
    captured)."""
    var pi = s._program_index(pid)
    if len(s.program_replays[pi]) == 0 or len(s.program_replays[pi][0].trained) == 0:
        return 0
    return s.program_replays[pi][0].trained[0].program.n_nodes()


def _fit[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], pid: Int, data: List[Float32], parameter: Int, rate: Float32,
) raises:
    """One step of plain SGD on the program's own scalar output, `parameter` alone trained, as Program.fit's entry makes
    it (autograd/program_entries.mojo `program_fit_native`): the step's description looked for, then the fit."""
    var opt = s.optimizer(OpsOptimizerRequest(0, False, 0, 1, rate, Float32(0.0), Float32(0.9), Float32(0.999),
                                              Float32(1e-8), Float32(0.0), Float32(0.1), Float32(0.0)))
    var parameters: List[Int] = [parameter]
    var srcs = List[CastIn]()
    srcs.append(CastIn.f32_c(Int(data.unsafe_ptr()), 1, 2))
    var shapes = List[ShapeN]()
    shapes.append(ShapeN.of(dims2(1, 2)))
    var curve = List[Float32](length=1, fill=Float32(0))
    keep_training(s, pid, parameters)
    _ = train_program_control(s, pid, srcs, shapes, CastIn.f32_c(0, 1, 1), 0, Float32(1.0), opt, parameters, 1, 1, False,
                              UInt64(0), FP(unsafe_from_address=Int(curve.unsafe_ptr())), 0, 0)
    _ = len(data)
    _ = len(curve)


def run_step_case[E: Exec & Movable & Deinitable](mut s: OpsSession[E], which: Int) raises:
    """The two fits (the file's note)."""
    var ones: List[Float32] = [1.0, 1.0]
    if which == 0:
        var data: List[Float32] = [1.0, -3.0]
        var halves: List[Float32] = [0.5, 0.5]
        var x = tensor(s, data, dims2(1, 2))
        var c = tensor(s, halves, dims2(1, 2))
        var w = tensor(s, ones, dims2(2, 1))
        var h = op1(s, _RELU, op2(s, _ADD, scale(s, x, 2.0), c))
        var y = total(s, op2(s, _MATMUL, h, w))
        var ins: List[Int] = [x]
        var outs: List[Int] = [y]
        var pid = s.capture(ins, outs)
        var fused = 3 if _FUSED and _KEPT else 0  # the chain, the product, the sum
        _fit(s, pid, data, w, Float32(0.5))
        var w1: List[Float32] = [-0.25, 1.0]
        same_words(values(s, w, dims2(2, 1)), w1, "step case 0: w after the fit that trains it")
        require(_step_nodes(s, pid) == fused, "step case 0: the description of the step that trains w holds "
                + String(_step_nodes(s, pid)) + " operations, expected " + String(fused))
        _fit(s, pid, data, c, Float32(0.5))
        var c1: List[Float32] = [0.625, 0.5]
        same_words(values(s, c, dims2(1, 2)), c1, "step case 0: c after the fit that trains it")
        same_words(values(s, w, dims2(2, 1)), w1, "step case 0: w after the fit that trains c")
        # lane w1199 (applied by lane w1200b): with the chain's backward a = 2 x, b = a + c, h = relu(b) are one chain
        # though b and h are on the gradient's way (c is read by b alone): the chain, the product, the sum
        var with_c = 3 if _THROUGH and _KEPT else 0
        require(_step_nodes(s, pid) == with_c, "step case 0: the description of the step that trains c holds "
                + String(_step_nodes(s, pid)) + " operations, expected " + String(with_c))
        _fit(s, pid, data, w, Float32(0.5))
        var w2: List[Float32] = [-1.5625, 1.0]
        same_words(values(s, w, dims2(2, 1)), w2, "step case 0: w after the third fit")
        require(_step_nodes(s, pid) == fused, "step case 0: the description for w was not made again")
        return
    if which == 2:
        var data: List[Float32] = [1.0, -3.0]
        var x = tensor(s, data, dims2(1, 2))
        var w = tensor(s, ones, dims2(2, 1))
        var h = op2(s, _ADD, op1(s, _RELU, x), op1(s, _RELU, x))
        var y = total(s, op2(s, _MATMUL, h, w))
        var ins: List[Int] = [x]
        var outs: List[Int] = [y]
        var pid = s.capture(ins, outs)
        _fit(s, pid, data, w, Float32(0.5))
        var w1: List[Float32] = [0.0, 1.0]
        same_words(values(s, w, dims2(2, 1)), w1, "step case 2: w after the fit")
        # one relu, the addition, the product, the sum; with the chain, the relu and the addition are one
        var left = (3 if _FUSED else 4) if _KEPT else 0
        require(_step_nodes(s, pid) == left, "step case 2: the step's description holds " + String(_step_nodes(s, pid))
                + " operations, expected " + String(left))
        return
    if which == 3:
        var data: List[Float32] = [1.0, 2.0]
        var x = tensor(s, data, dims2(1, 2))
        var w = tensor(s, ones, dims2(2, 1))
        var z = op2(s, _MATMUL, x, w)
        var y = total(s, op2(s, _ADD, scale(s, z, 2.0), scale(s, z, 2.0)))
        var ins: List[Int] = [x]
        var outs: List[Int] = [y]
        var pid = s.capture(ins, outs)
        _fit(s, pid, data, w, Float32(0.25))
        var w1: List[Float32] = [0.0, -1.0]
        same_words(values(s, w, dims2(2, 1)), w1, "step case 3: w after the fit")
        # Without the chain's backward: nothing is rewritten (both scales are on the gradient's way and stay two). With
        # it (lane w1199's order rule, read through by lane w1200b against `_fuse_chains` as applied): the FIRST scale
        # may not join the addition (z, which a gradient flows to, is read by the second scale between them); the
        # SECOND may (no reader of z stands between it and the addition), so the step holds the product, the first
        # scale, the chain (second scale, addition) and the sum: 4; with the chain's reduction the sum is the chain's
        # last step: 3. z's two terms keep their order (the chain's, then the first scale's), so w is the same words.
        var twice = (3 if _FOLDS else 4) if _THROUGH and _KEPT else 0
        require(_step_nodes(s, pid) == twice, "step case 3: the step's description holds " + String(_step_nodes(s, pid))
                + " operations, expected " + String(twice))
        return
    var data: List[Float32] = [1.0, 2.0]
    var x = tensor(s, data, dims2(1, 2))
    var w = tensor(s, ones, dims2(2, 1))
    var y = total(s, op1(s, _RELU, scale(s, op2(s, _MATMUL, x, w), 2.0)))
    var ins: List[Int] = [x]
    var outs: List[Int] = [y]
    var pid = s.capture(ins, outs)
    _fit(s, pid, data, w, Float32(0.25))
    var w1: List[Float32] = [0.5, 0.0]
    same_words(values(s, w, dims2(2, 1)), w1, "step case 1: w after the fit through two maps")
    # lane w1199: with the chain's backward the two maps are one chain (the product, the chain, the sum); with the
    # chain's reduction too, the sum is that chain's last step (the product, the chain)
    var maps = (2 if _FOLDS else 3) if _THROUGH and _KEPT else 0
    require(_step_nodes(s, pid) == maps, "step case 1: the step's description holds " + String(_step_nodes(s, pid))
            + " operations, expected " + String(maps))


# The host column: each case on its own host session, the cases across host cores. The device column: DeviceExec
# shares sequence_ctx() and its pool, so the cases run one after another (as core_ops_program's).
def test_step_description() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_step(which: Int) raises:
            var s = OpsSession[HostExec](HostExec(), False)
            try:
                run_step_case(s, which)
            except error:
                s.close()
                raise error
            s.close()
        check_cases("step_description", STEP_CASES, host_step)
    else:
        def device_step(which: Int) raises:
            var s = OpsSession[DeviceExec](DeviceExec(), False)
            try:
                run_step_case(s, which)
            except error:
                s.close()
                raise error
            s.close()
        check_cases_serial("step_description", STEP_CASES, device_step)


def test_chain_fusion() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var s = OpsSession[HostExec](HostExec(), False)
            try:
                run_chain_fusion_case(s, which)
            except error:
                s.close()
                raise error
            s.close()
        check_cases("chain_fusion", CHAIN_FUSION_CASES, host_case)
    else:
        def device_case(which: Int) raises:
            var s = OpsSession[DeviceExec](DeviceExec(), False)
            try:
                run_chain_fusion_case(s, which)
            except error:
                s.close()
                raise error
            s.close()
        check_cases_serial("chain_fusion", CHAIN_FUSION_CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
