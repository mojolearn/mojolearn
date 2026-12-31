# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE `fast`-ONLY GRAPH REWRITES OF A COMPOSED PROGRAM (lane w1176, 2026-12-30; ~/mojolearn-evidence/w1176/fusion.md and
step_graph.md, "fast alone").

Compiled into a build only where it does NOT promise identical bits (`checks/mode_policy.mojo` `FAST_BUILD`):
autograd/program_optimize.mojo reaches this file through `comptime if FAST_BUILD` branches inside `_through_gradients`
and `_fold_scales`, and through nothing else. Each rewrite is an experiment behind its own define, DEFAULT OFF until its
A/B (AGENTS.md "Experiments"; rows in docs/apple-fast/EXPERIMENTS.md, "written, A/B owed"); defining one in an
`identical` build is a compile error there (`_passes`).

  -D MOJOLEARN_GRAPH_FAST_TRAIN_MERGE=1   GRAPH_FAST_TRAIN_MERGE. In a training step's description the structural passes
        (view composition, exact duplicate elimination) also rewrite values a gradient flows through. Two equal
        differentiated nodes become one, and a view reads past the view it read: each value's gradient is then summed
        over another set of readers in another order (lane w1133's rule 2: ((c3 + c2) + c1) by creation). The same
        derivative, another association of its sum: the bits of the gradients move, so of every trained parameter after
        one step. A random operation is still never merged or moved (rule 1). What it saves: the forward launches of
        every duplicate and its backward's launches.
  -D MOJOLEARN_GRAPH_FAST_SCALE_FOLD=1    GRAPH_FAST_SCALE_FOLD. scale(scale(x, a), b), the inner one read by the outer
        alone, is scale(x, a b): one multiplication a word for two, the factor rounded once on the host where the two
        products rounded twice on the device ((x a) b against x (a b): constant folding across a float rounding). A pair
        whose product is no normal number (zero, subnormal, infinite or NaN) is left as it is: the folded factor would
        lose words the two products keep. For every other pair the error bound is the same (two roundings either way) and
        nothing can overflow or be flushed between the two products. Off
        every gradient's way and off every value written in place, as every pass. What it saves: a launch, and a store
        and a load of every word, a pair of scales.

Self-contained: this module imports the program's words and the declared operation codes, never
autograd/program_optimize.mojo, so the dispatch adds no import cycle. State: none."""
from std.sys.compile import is_defined
from autograd.program import OpsProgram
from autograd.op_declared import OPC_SCALE

comptime GRAPH_FAST_TRAIN_MERGE = is_defined["MOJOLEARN_GRAPH_FAST_TRAIN_MERGE"]()
comptime GRAPH_FAST_SCALE_FOLD = is_defined["MOJOLEARN_GRAPH_FAST_SCALE_FOLD"]()
#: the least normal and the largest finite float32: a folded factor lies between them
comptime _MIN_NORMAL = Float32(1.1754943508222875e-38)
comptime _MAX_FINITE = Float32(3.4028234663852886e38)


@always_inline
def _is_scale(p: OpsProgram, k: Int) -> Bool:
    """Node k is a scale the session admits: one operand, at least one float (its factor, the first)."""
    return p.code[k] == OPC_SCALE and p.a_at[k + 1] - p.a_at[k] == 1 and p.f_at[k + 1] - p.f_at[k] >= 1


def fast_scale_fold(mut p: OpsProgram, held: List[Bool], mut removable: List[Bool]) -> Int:
    """Fold every scale of a scale in `p`, in place (the module note): the outer scale reads what the inner one read and
    carries the product of the two factors; the inner one, read by nothing now, is marked in `removable` for the prune
    that follows. `held`: by value, then by parameter (autograd/program_optimize.mojo `_held_values`): the values no
    pass may rewrite; a held scale, a held inner scale and an inner scale whose operand is held stay as they are (the
    outer one reads that operand where it stands, later than the inner one did). Returns how many it folded. Node
    indices and counts do not change. Once a plan: two walks over the program's words."""
    var uses = List[Int](length=p.n_values(), fill=0)
    for i in range(len(p.args)):  # driver-loop: over captured graph references
        if p.args[i] >= 0:
            uses[p.args[i]] += 1
    for i in range(len(p.outs)):  # driver-loop: over externally consumed graph values
        if p.outs[i] >= 0:
            uses[p.outs[i]] += 1
    var changed = 0
    for k in range(p.n_nodes()):  # driver-loop: over the operations, first to last: a run of scales folds one by one
        if not _is_scale(p, k):
            continue
        var inner_value = p.args[p.a_at[k]]
        if inner_value < p.n_in:
            continue  # (an input or a parameter)
        var inner = inner_value - p.n_in
        if not _is_scale(p, inner) or uses[inner_value] != 1 or held[inner_value] or held[p.n_in + k]:
            continue
        var source = p.args[p.a_at[inner]]
        var source_at = source if source >= 0 else p.n_values() - source - 1
        if held[source_at]:
            continue
        # The product must be a normal number: 1e30 and 1e30 would fold to infinity where (1e-30 x 1e30) x 1e30 is
        # finite, 1e-30 and 1e-30 to zero where a large x gives a number; a NaN fails both tests
        var folded = p.fs[p.f_at[inner]] * p.fs[p.f_at[k]]
        var size = abs(folded)
        if not (size >= _MIN_NORMAL and size <= _MAX_FINITE):
            continue
        p.args[p.a_at[k]] = source
        p.fs[p.f_at[k]] = folded
        removable[inner] = True
        changed += 1
    return changed
