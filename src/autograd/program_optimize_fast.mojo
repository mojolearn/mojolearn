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

  -D MOJOLEARN_GRAPH_FAST_PRECISION=1     GRAPH_FAST_PRECISION. A product whose answer goes only to a map that does not
        enlarge an error, or into another product, is MARKED: it may read its operands in bfloat16 (`fast_half_products`:
        the rule; autograd/program_half_fast.mojo: what a marked node runs, where, its error bound and its size rule).
        A mark is one more integer word on the node; the graph's shape does not change.

Self-contained: this module imports the program's words and the declared operation codes, never
autograd/program_optimize.mojo, so the dispatch adds no import cycle. State: none."""
from std.sys.compile import is_defined
from autograd.program import OpsProgram
from autograd.op_declared import OPC_SCALE

#: LANE w1223's JUDGMENT (Fable, 2026-12-31; AGENTS.md "Fable judges the optimizer's switches"): BOTH ARE `fast`'s
#: DEFAULT, each ended by its `_OFF` define; no A/B owed. Each changes arithmetic (so it is `fast` alone, in this
#: marked module) and is obviously no slower:
#:   the merge through differentiated values removes the forward launches of every duplicate and its backward's; the
#:     derivative is the same, its sum taken in another association (`fast` promises no bits); no random operation is
#:     merged or moved. -D MOJOLEARN_GRAPH_FAST_TRAIN_MERGE_OFF=1 ends it.
#:   the scale of a scale is one launch for two and one rounding of the factor for two of every word, with the same
#:     error bound; a pair whose product is no normal number is left alone. -D MOJOLEARN_GRAPH_FAST_SCALE_FOLD_OFF=1
#:     ends it.
#: (The module note's "DEFAULT OFF until its A/B" above is how lane w1176 left them.)
comptime GRAPH_FAST_TRAIN_MERGE = not is_defined["MOJOLEARN_GRAPH_FAST_TRAIN_MERGE_OFF"]()
comptime GRAPH_FAST_SCALE_FOLD = not is_defined["MOJOLEARN_GRAPH_FAST_SCALE_FOLD_OFF"]()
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


# ---------------------------------------------------------------- half precision (lane w1195; the module note)
from autograd.op_declared import op_declares, op_family, OPD_HALF_OK, OPD_WORD_MAP, OPC_LINEAR, OPF_FUNCTION

comptime GRAPH_FAST_PRECISION = is_defined["MOJOLEARN_GRAPH_FAST_PRECISION"]()

#: the mark: a node's last integer word, "16 bits". A matmul records no integer: marked, [16]. A linear records its
#: activation and, optionally, its weight's layout (0 when absent): marked, [activation, layout, 16]
comptime HALF_WORD = 16


@always_inline
def half_marked(code: Int, ints: List[Int]) -> Bool:
    """Whether a node of operation `code` with these integer words carries the mark."""
    var words = len(ints)
    if code == OPC_LINEAR:
        return words == 3 and ints[2] == HALF_WORD
    return words == 1 and ints[0] == HALF_WORD and _is_half_product(code)


@always_inline
def _is_half_product(code: Int) -> Bool:
    """Operation `code` is a product that may read its operands in half precision (OPD_HALF_OK, and no map)."""
    return (op_declares(code) & (OPD_HALF_OK | OPD_WORD_MAP)) == OPD_HALF_OK


@always_inline
def _is_half_map(code: Int) -> Bool:
    """Operation `code`, of one operand, is a map that may read a half product's answer."""
    return (op_declares(code) & (OPD_HALF_OK | OPD_WORD_MAP)) == (OPD_HALF_OK | OPD_WORD_MAP)


def fast_half_products(mut p: OpsProgram, held: List[Bool]) -> Int:
    """Mark the products of `p` that may read their operands in half precision (HALF_WORD on the node); returns how many.

    THE RULE, from what the operations declare and nothing of a shape (what a shape decides is asked at the run:
    autograd/program_half_fast.mojo `half_product_takes`). A matmul or a linear is marked when
      - its answer is not `held` (by value, then by parameter: autograd/program_optimize.mojo `_held_values`): no
        gradient flows through it and nothing writes it in place. A trained product is never marked: half precision on
        a gradient's way is the caller's to ask for, with a gradient scaler;
      - no operand of it is the answer of a public function or an estimator, whose precision is its own contract;
      - its answer is read only by maps that do not enlarge an error (relu, sigmoid, tanh, gelu, clip) and by products,
        as a factor and not as a bias, and is no output of the program. So it never reaches a reduction, a loss, a
        normalization, a division or a sum of nearly equal numbers directly. A linear that applies its own relu, sigmoid
        or tanh has met the map inside the node: who reads it is not asked. One that applies a softmax is never marked.
    A node whose integer words are not the ones the session records is left alone. Node indices, operands and counts do
    not change. Once a plan: three walks over the program's words."""
    # by value: something reads it that may not read a half product's answer
    var exact = List[Bool](length=p.n_values(), fill=False)
    for i in range(len(p.outs)):  # driver-loop: over externally consumed graph values
        if p.outs[i] >= 0:
            exact[p.outs[i]] = True
    for k in range(p.n_nodes()):  # driver-loop: over the operations: who reads what
        var first = p.a_at[k]
        var operands = p.a_at[k + 1] - first
        var takes = 0  # the leading operands that may be a half product's answer
        if _is_half_product(p.code[k]):
            takes = 2
        elif operands == 1 and _is_half_map(p.code[k]):
            takes = 1
        for i in range(takes, operands):  # driver-loop: over operand references
            if p.args[first + i] >= 0:
                exact[p.args[first + i]] = True
    var ints = List[Int](capacity=len(p.ints) + 2)
    var starts = List[Int](capacity=len(p.i_at))
    starts.append(0)
    var marked = 0
    for k in range(p.n_nodes()):  # driver-loop: over the operations: the marks, and every node's words copied
        var first = p.i_at[k]
        var words = p.i_at[k + 1] - first
        for i in range(words):  # driver-loop: over a node's integer words
            ints.append(p.ints[first + i])
        if _is_half_product(p.code[k]) and not held[p.n_in + k] and _operands_plain(p, k):
            var linear = p.code[k] == OPC_LINEAR
            var operands = p.a_at[k + 1] - p.a_at[k]
            var may = False
            if linear:
                if (operands == 2 or operands == 3) and (words == 1 or words == 2):
                    var act = p.ints[first]
                    may = (act >= 1 and act <= 3) or (act == 0 and not exact[p.n_in + k])
            else:
                may = operands == 2 and words == 0 and not exact[p.n_in + k]
            if may:
                if linear and words == 1:
                    ints.append(0)  # (the layout an absent word means)
                ints.append(HALF_WORD)
                marked += 1
        starts.append(len(ints))
    if marked > 0:
        p.ints = ints^
        p.i_at = starts^
    return marked


def _operands_plain(p: OpsProgram, k: Int) -> Bool:
    """No operand of node k is the answer of a public function or an estimator."""
    for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over operand references
        var node = p.args[i] - p.n_in  # (negative: an input or a parameter)
        if node >= 0 and op_family(p.code[node]) == OPF_FUNCTION:
            return False
    return True
