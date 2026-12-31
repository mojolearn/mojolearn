# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT DARTRegressor PREDICTS, THROUGH ITS FIT, IN THE FIT'S TARGETS (lane w1250), answered by gbdt/rule_rows_dart.mojo. With the splits
of every tree standing, the leaf each row reaches is constant, and which trees a round drops reads no data at all: the weights of the trees,
the rates and the draws of drop_seed alone (xtrees/api_kernels.mojo `dart_thresholds`, `dart_rescale`, the fit's own bodies, run here
once when the rule is made). What is left is linear in y:

  F = the mean of y
  a round: D = the sum of the dropped trees' leaves at their weights;  a leaf's value v = sum (y - (F - D)) / (rows + lambda), over the
      fit's rows in the leaf;  F <- F - D + factor D + shrink v
  predict(q) = the mean of y + the sum over the trees of its final weight times v at q's leaf

In X the answer is constant between the thresholds, and a backward that asks for that gradient is refused by its name. REFUSED in words:
reg_alpha and max_delta_step (their leaves bend), rows drawn for a tree (subsample with subsample_freq), more than MOST_ROUNDS trees, and what
the recursion does not give again in float32.

CARE: once per node, output and set of shapes: the schedule of the drops is a pass over the trees a round, the walk two reads a level.
State: none. Unsafe memory operations: the addresses of the schedule's own lists, handed to the fit's bodies for the one call."""
from autograd.function_rule_kit import RuleCall, RULE_LE
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _add_at, _counting, _index, _spread
from autograd.member_family import MEMBER_FIT_ROWS, MEMBER_FIT_TARGET
from xtrees.api_kernels import dart_rescale, dart_thresholds
from xtrees.ops import draw, stream_base
from xtrees.trees_boost_run import _dart_thr
from core.hostptr import f32_ptr, f64_ptr

comptime MOST_ROUNDS = 512
comptime _MOST_LEVELS = 256
comptime _MOST_VALUES = 67108864
#: gbdt/trees_dart_rounds_run.mojo DART_M_NODE_START and DART_M_WORDS
comptime _NODE_START = 2
comptime _WORDS = 11


struct _Schedule(Movable):
    """What the rounds do beside the data: for each, the trees it drops and their weights then, its shrink and its factor; at the end
    every tree's weight."""
    var dropped: List[List[Int]]
    var weights: List[List[Float64]]
    var shrink: List[Float64]
    var factor: List[Float64]
    var final: List[Float64]

    def __init__(out self, call: RuleCall, rounds: Int) raises:
        self.dropped = List[List[Int]]()
        self.weights = List[List[Float64]]()
        self.shrink = List[Float64]()
        self.factor = List[Float64]()
        self.final = List[Float64](length=rounds, fill=0.0)
        var rate = call.real("learning_rate", 0.1)
        var drop_rate = call.real("drop_rate", 0.1)
        var most = call.whole("max_drop", 50)
        var uniform = call.truth("uniform_drop", False)
        var other = call.truth("xgboost_dart_mode", False)
        var seed = call.whole("drop_seed", 4 if not call.named("drop_seed") else 0)
        var skip_below = UInt64(_dart_thr(call.real("skip_drop", 0.5)))
        var weights = List[Float64](length=rounds, fill=0.0)
        var small = List[Float32](length=rounds, fill=Float32(0))
        var limits = List[Int64](length=rounds, fill=Int64(0))
        var flags = List[Int32](length=rounds, fill=Int32(0))
        var sum: List[Float64] = [0.0]
        for t in range(rounds):  # driver-loop: over the boosting rounds (model structure, once a node)
            var gone = List[Int]()
            var at = List[Float64]()
            if t > 0:
                dart_thresholds(f64_ptr(Int(weights.unsafe_ptr())), f64_ptr(Int(self.final.unsafe_ptr())),
                                f32_ptr(Int(small.unsafe_ptr())),
                                MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(limits.unsafe_ptr())), sum[0], t, 1,
                                uniform, most, drop_rate)
                var base = stream_base(seed, t)
                var skip = (draw(base, 0) >> 11) < skip_below
                for e in range(t):  # small-loop(the trees so far)
                    var out_now = not skip and (draw(base, e + 1) >> 11) < UInt64(limits[e])
                    flags[e] = Int32(1) if out_now else Int32(0)
                    if out_now:
                        gone.append(e)
                        at.append(self.final[e])
            var made = dart_rescale(f64_ptr(Int(weights.unsafe_ptr())), f64_ptr(Int(self.final.unsafe_ptr())),
                                    f64_ptr(Int(sum.unsafe_ptr())), Int(flags.unsafe_ptr()) if t > 0 else 0, t, 1, uniform, other, rate)
            self.dropped.append(gone^)
            self.weights.append(at^)
            self.shrink.append(made[1])
            self.factor.append(made[2])
        _ = len(weights)  # read and written through their addresses above (AGENTS.md part 6)
        _ = len(small)
        _ = len(limits)
        _ = len(flags)
        _ = len(sum)


def _levels(call: RuleCall) -> Int:
    """The most splits between a root and a leaf."""
    var by_leaves = max(call.whole("num_leaves", 31) - 1, 1)
    var depth = call.whole("max_depth", -1)
    return min(by_leaves, depth) if depth > 0 else by_leaves


def dart_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """The trees' nodes; False: no rule for these arguments."""
    var x = call.array("X")
    var rows = call.array(MEMBER_FIT_ROWS)
    if x < 0 or rows < 0 or call.array(MEMBER_FIT_TARGET) < 0 or call.in_shapes[x].ndim != 2:
        return False
    if call.real("reg_alpha", 0.0) != 0.0 or call.real("max_delta_step", 0.0) != 0.0 or _levels(call) > _MOST_LEVELS:
        return False
    if call.real("subsample", 1.0) < 1.0 and call.whole("subsample_freq", 0) > 0:
        return False
    var rounds = call.whole("#_members", 0)
    var nodes = call.whole("#_colid", 0)
    if rounds < 1 or rounds > MOST_ROUNDS or nodes < 1:
        return False
    if (call.in_shapes[x].d[0] + call.in_shapes[rows].d[0]) * rounds > _MOST_VALUES:
        return False
    names.append(String("_members"))
    dims.append([rounds, _WORDS])
    names.append(String("#_colid"))
    dims.append([nodes])
    names.append(String("_quesval"))
    dims.append([nodes])
    names.append(String("#_left_child"))
    dims.append([nodes])
    return True


def _reached(call: RuleCall, mut s: RuleStatement, x: Int, starts: Int) raises -> Int:
    """(rounds, n): the node of its own tree each row of x comes to rest in."""
    var n = s.p.dim(x, 0)
    var rounds = s.p.dim(starts, 0)
    var still = s.hold(x)
    var lines = _spread(s.p, s.p.reshape(_counting(s.p, n), [1, n]), [rounds, n])
    var at = s.p.full([rounds, n], Float32(0))
    for _ in range(_levels(call)):  # small-loop(the levels of a tree)
        var node = s.p.add(starts, at)
        var left = _index(s.p, s.others[3], [node], [rounds, n])
        var column = s.formula(String("where(lt(l,0),0,c)"), [String("l"), String("c")],
                               [left, _index(s.p, s.others[1], [node], [rounds, n])])
        var value = _index(s.p, still, [lines, column], [rounds, n])
        var goes = s.p.compare(RULE_LE, value, _index(s.p, s.others[2], [node], [rounds, n]))
        at = s.formula(String("where(lt(l,0),a,where(g,l,l+1))"), [String("l"), String("a"), String("g")], [left, at, goes])
    return s.hold(at)


def dart_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var rows = s.arg(String(MEMBER_FIT_ROWS))
    var m = s.p.dim(rows, 0)
    var n = s.p.dim(x, 0)
    if call.in_ids[call.array(MEMBER_FIT_TARGET)] or call.out_shape.count() != n:
        return -1
    var y = s.p.reshape(s.arg(String(MEMBER_FIT_TARGET)), [m])
    var rounds = s.p.dim(s.others[0], 0)
    var plan = _Schedule(call, rounds)
    var starts = s.p.narrow(s.others[0], 1, _NODE_START, 1)
    var here = _reached(call, s, x, starts)
    var there = _reached(call, s, rows, starts)
    var bins = 2 * max(call.whole("num_leaves", 31), 1)
    var penalty = s.constant(call.real("reg_lambda", 0.0))
    var ones = s.p.full([m], Float32(1))
    var f = s.p.add(s.mean(y, [0]), s.p.full([m], Float32(0)))
    var made = s.p.add(s.mean(y, [0]), s.p.full([n], Float32(0)))
    var each = List[Int]()  # the trees' answers at the fit's rows, before their weights
    for t in range(rounds):  # driver-loop: over the rounds, each of which starts from the scores of the one before it
        var gone = -1
        for k in range(len(plan.dropped[t])):  # small-loop(the trees this round drops)
            var part = s.p.scale(each[plan.dropped[t][k]], Float32(plan.weights[t][k]))
            gone = part if gone < 0 else s.p.add(gone, part)
        if gone >= 0:
            f = s.p.sub(f, gone)
        var leaf = s.p.line(s.p.narrow(there, 0, t, 1))
        var above = _add_at(s.p, [bins], [leaf], [m], s.p.sub(y, f))
        var below = s.p.add(_add_at(s.p, [bins], [leaf], [m], ones), penalty)
        var values = s.formula(String("where(gt(h,0),g/where(gt(h,0),h,1),0)"), [String("g"), String("h")], [above, below])
        var own = _index(s.p, values, [leaf], [m])
        each.append(own)
        if gone >= 0:
            f = s.p.add(f, s.p.scale(gone, Float32(plan.factor[t])))
        f = s.p.add(f, s.p.scale(own, Float32(plan.shrink[t])))
        var asked = _index(s.p, values, [s.p.line(s.p.narrow(here, 0, t, 1))], [n])
        made = s.p.add(made, s.p.scale(asked, Float32(plan.final[t])))
    stated_checked(s, made, s.answer)
    return made
