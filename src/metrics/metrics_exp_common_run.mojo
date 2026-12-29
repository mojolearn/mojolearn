# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# RUN pieces shared by the classification, ranking and clustering metric
# doors: typed only, no Python import (tools/python_free_dirs.sh). Lane
# metric-programs-2 (2026-11-12): split from metrics_exp_common.mojo.
from std.memory import bitcast
from core.d64_words import dsqrt64  # the owned float64 square root: IEEE's, the same word on every host
from core.host_column import host_items
from core.metrics_program_plan import MetricProgramPlan, PAIR_P, PAIR_E, PAIR_MI, PAIR_EMI, PAIR_COUNT, PAIR_WORDS
from core.arena_prog_run import MetricRoute, MetricArenaOwner, metric_inputs_run, metric_slots_run_words
from std.memory import unsafe_memcpy
from core.metric_codes import (
    CLUSTER_OP_RAND, CLUSTER_OP_ADJUSTED_RAND, CLUSTER_OP_MUTUAL_INFO, CLUSTER_OP_HOMOGENEITY, CLUSTER_OP_COMPLETENESS,
    CLUSTER_OP_V_MEASURE, CLUSTER_OP_FOWLKES_MALLOWS,
)
from metrics.impl.stats.detail.sf_epilogue_core import ari_value
from metrics.impl.stats.detail.v_measure_compose import v_measure_from
from metrics.metric_side_run import side_mapped, side_own_classes # lane w708c

comptime MX_NONE = -1


def mx_nan() -> Float64:
    return bitcast[DType.float64](UInt64(0x7FF8000000000000))


def mx_inf() -> Float64:
    return bitcast[DType.float64](UInt64(0x7FF0000000000000))


def mx_isnan(x: Float64) -> Bool:
    return x != x


def mx_isinf(x: Float64) -> Bool:
    return x == x and x - x != 0.0


def mx_class_code(kind: Int, item: Int) -> String:
    """The `array.array` code holding one class item of a label buffer."""
    if kind == 1:  # signed
        if item == 1:
            return "b"
        if item == 2:
            return "h"
        if item == 4:
            return "i"
        return "q"
    if item == 1:
        return "B"
    if item == 2:
        return "H"
    if item == 4:
        return "I"
    return "Q"


# Moved verbatim from bindings/metrics_exp_cluster_run.mojo (lane bindings-inline, 2026-11-22).
# RUN part of bindings/metrics_exp_cluster.mojo: typed Mojo only (no Python
# imports). The binary64 epilogue of NMI and AMI.

def _generalized_average(U: Float64, V: Float64, method: Int) raises -> Float64:
    if method == 0:
        return V if V < U else U
    if method == 1:
        var x = U * V
        if x < 0.0:
            raise Error("ValueError: math domain error")
        return dsqrt64(x)
    if method == 2:
        return (U + V) / 2
    return V if V > U else U


def nmi_finish(mi: Float64, entropy_true: Float64, entropy_pred: Float64, method: Int) raises -> Float64:
    """RUN: NMI from the program's MI and the two entropies (lane
    entangled-programs: moved out of the door, same order of operations)."""
    if mi == 0:
        return 0.0
    return mi / _generalized_average(entropy_true, entropy_pred, method)


def ami_finish(mi: Float64, emi: Float64, entropy_true: Float64, entropy_pred: Float64, method: Int) raises -> Float64:
    """RUN: AMI's binary64 epilogue (the eps guards on numerator and
    denominator), moved out of the door unchanged."""
    var norm = _generalized_average(entropy_true, entropy_pred, method)
    var eps = 2.220446049250313e-16
    var den = norm - emi
    if den < 0:
        den = -eps if -eps < den else den
    else:
        den = eps if eps > den else den
    var num = mi - emi
    if num < 0:
        num = -eps if -eps < num else num
    else:
        num = eps if eps > num else num
    return num / den


def contingency_dtype_code(name: String) -> Int:
    """RUN: the requested dtype's cast code for `mexp_cast_i64` (0 int32,
    1 float64, 2 float32), -1 for the int64 counts as they are, -2 for a name that is none of them (lane w848: it was
    read as int64, so dtype=float, whose name is 'float', answered integers). 'float' and 'int' are NumPy's float64 and
    int64."""
    if name == "int32":
        return 0
    if name == "float64" or name == "float":
        return 1
    if name == "float32":
        return 2
    if name == "int64" or name == "int":
        return -1
    return -2


# ---------------------------------------------------------------- the contingency program, typed
# Lane mf-score5 (2026-11-23): `_contingency` (bindings/metrics_exp_cluster_door.mojo)
# assembled its program over pins; it is one builder here (the door pins its
# inputs in the builder's order; the search scorers' RUN calls it over typed
# codes), and `cluster_mi_run` is normalized / adjusted mutual information
# over typed codes. The same stages in the same order: the bits do not move.


@fieldwise_init
struct ContingencySlots(ImplicitlyCopyable, Movable):
    """`_contingency`'s program offsets: the counts (and the eps matrix),
    the row and column sums, the pair confusion, the entropies, MI, EMI."""
    var C: Int
    var F: Int
    var R: Int
    var K: Int
    var P: Int
    var E: Int
    var MI: Int
    var EMI: Int


def contingency_stages(mut plan: MetricProgramPlan, n: Int, ka: Int, kb: Int, has_eps: Bool, eps: Float64,
                       mi: Bool, emi: Bool) raises -> ContingencySlots:
    """`_contingency`'s program over its inputs A and B (n int32 codes of
    each clustering into its own sorted classes, ka and kb of them), in that
    order."""
    var A = plan.input(n)
    var B = plan.input(n)
    var key = plan.scratch(n)
    var kk = max(ka, kb)
    plan.stage_op("pair_key", n, [A, B, key, kk, 0])
    var m = kk * kk
    var off = plan.scratch(m + 1)
    var order = plan.scratch(n)
    plan.stage_op("group_sort", 1, [key, n, m, off, order])
    var cells = ka * kb
    var EPS = MX_NONE
    if has_eps:
        EPS = plan.input_f64(eps)
    var C = plan.want(plan.alloc(2 * cells), 2 * cells, -1, 1)
    var F = MX_NONE
    if has_eps:
        F = plan.want(plan.alloc(2 * cells), 2 * cells, -1, 1)
    var R = plan.want(plan.alloc(2 * ka), 2 * ka, -1, 1)
    var K = plan.want(plan.alloc(2 * kb), 2 * kb, -1, 1)
    var P = plan.want(plan.alloc(8), 8, -1, 1)
    var E = plan.want(plan.alloc(4), 4, -1, 1)
    var MI = MX_NONE
    if mi:
        MI = plan.want(plan.alloc(2), 2, -1, 1)
    var EMI = MX_NONE
    if emi:
        EMI = plan.want(plan.alloc(2), 2, -1, 1)
    plan.stage_op("cont_stats", 1, [off, ka, kb, kk, EPS, C, F, R, K, P, E, MI, EMI, n])
    return ContingencySlots(C, F, R, K, P, E, MI, EMI)


@always_inline
def pairs_listed(n: Int, ka: Int, kb: Int) -> Bool:
    """Whether two clusterings of ka and kb classes are compared by the list of the pairs that hold a row
    (`pair_list_stages`) instead of the matrix of every pair: where the matrix form's table of max(ka, kb)^2 cells passes
    CLU_MAX_CELLS. The list has n entries at most. A function of the counts alone: every column takes the same form."""
    var kk = max(ka, kb)
    return n > 0 and kk * kk > CLU_MAX_CELLS


def pair_list_stages(mut plan: MetricProgramPlan, n: Int, ka: Int, kb: Int, mi: Bool, emi: Bool,
                     listed: Bool) raises -> Tuple[Int, Int]:
    """`contingency_stages` of many classes: its inputs A and B, its statistics without its matrix. Returns (OUT, LIST):
    the PAIR_* words (core/metrics_program_plan.mojo) at OUT and, `listed`, the pairs that hold a row at LIST: n Int32
    words each of first classes, second classes and counts, OUT + PAIR_COUNT of them written, by first class, then by
    second (LIST is -1 without). The rows are sorted by B, then stably by A; the stages are x_metrics/pair_list.mojo's."""
    var A = plan.input(n)
    var B = plan.input(n)
    var off_b = plan.scratch(kb + 1)
    var by_b = plan.scratch(n)
    plan.stage_op("group_sort", 1, [B, n, kb, off_b, by_b])
    var first = plan.scratch(n)
    plan.stage_op("gather_i32", n, [A, by_b, first])
    var off_a = plan.scratch(ka + 1)
    var by_a = plan.scratch(n)
    plan.stage_op("group_sort", 1, [first, n, ka, off_a, by_a])
    var OUT = plan.want(plan.alloc(PAIR_WORDS), PAIR_WORDS, -1, 1)
    var LIST = MX_NONE
    if listed:
        LIST = plan.alloc(3 * n)
        for part in range(3):  # small-loop(the first classes, the second ones, the counts)
            _ = plan.want(LIST + part * n, n, OUT + PAIR_COUNT, 1)
    plan.stage_op("pair_stats", 1, [A, B, off_a, off_b, by_a, by_b, n, ka, kb, OUT, 1 if mi else 0, LIST])
    if emi:
        # the classes of each side by size: W distinct sizes at most, an outside caller's empty classes (size 0) included
        var w = Int(dsqrt64(Float64(2 * n))) + 2
        var W = min(w, max(ka, kb))
        var words = List[Int](capacity=11)
        for side in range(2):  # small-loop(the two sides)
            var k = ka if side == 0 else kb
            var size = plan.scratch(k)
            plan.stage_op("off_diff", k, [off_a if side == 0 else off_b, k, size])
            var off = plan.scratch(n + 2)
            var order = plan.scratch(k)
            plan.stage_op("group_sort", 1, [size, k, n + 1, off, order])
            words.append(size)
            words.append(order)
            words.append(off)
            words.append(k)
        words.append(n)
        words.append(OUT + PAIR_EMI)
        words.append(W)
        plan.stage_op("size_emi", 1, words)
    return (OUT, LIST)


def cluster_mi_run(route: MetricRoute, adjusted: Bool, truth: Int, pred: Int, n: Int, k: Int,
                   method: Int) raises -> Float64:
    """THE TYPED RUN of `normalized_mutual_info_score` (adjusted False) or
    `adjusted_mutual_info_score` (adjusted True) over two clusterings given
    as n int32 class codes in 0 .. k-1 (each mapped to its own sorted
    classes, as the door's encoder does; codes keep their labels' order),
    `method` the average method word (2: 'arithmetic'). The door's order
    (bindings/metrics_exp_cluster_door.mojo `_nmi`, `_ami`). No Python."""
    # each clustering's own classes: the class tables the program maps the two code inputs through first
    # (one program counts both)
    var held = List[Int]()
    var tables = side_own_classes(route, [truth, pred], n, k, held)
    var ka = held[0]
    var kb = held[1]
    if (ka == kb and kb == 1) or (ka == kb and kb == 0):
        return 1.0
    if adjusted and (ka == 1 or kb == 1):
        return 0.0
    var plan = MetricProgramPlan()
    var at = _mi_stages(plan, n, ka, kb, adjusted)
    plan = side_mapped(plan, 0, n, tables)
    var addresses: List[Int] = [truth, pred]
    var sizes: List[Int] = [n, n]
    var arena = metric_inputs_run(route, plan, addresses, sizes)
    if adjusted:
        return ami_finish(arena.f64(at[1]), arena.f64(at[2]), arena.f64(at[0]), arena.f64(at[0] + 2), method)
    return nmi_finish(arena.f64(at[1]), arena.f64(at[0]), arena.f64(at[0] + 2), method)


def _mi_stages(mut plan: MetricProgramPlan, n: Int, ka: Int, kb: Int, adjusted: Bool) raises -> Tuple[Int, Int, Int]:
    """The program of normalized or adjusted mutual information in the form the class counts name (`pairs_listed`): where the
    two entropies, the mutual information and (adjusted) the expected one lie."""
    if pairs_listed(n, ka, kb):
        var OUT = pair_list_stages(plan, n, ka, kb, True, adjusted, False)[0]
        return (OUT + PAIR_E, OUT + PAIR_MI, OUT + PAIR_EMI)
    var r = contingency_stages(plan, n, ka, kb, False, 0.0, True, adjusted)
    return (r.E, r.MI, r.EMI)


@fieldwise_init
struct PairForms(ImplicitlyCopyable, Movable):
    """What the label-pair scores of two clusterings are made of: twice the rows' pairs that both put apart (`apart`), the
    second alone puts together (`second`), the first alone (`first`) and both (`both`); the two entropies; the mutual
    information (0 where it was not asked)."""
    var apart: Int
    var second: Int
    var first: Int
    var both: Int
    var entropy_first: Float64
    var entropy_second: Float64
    var information: Float64


def _pair_information(operation: Int) -> Bool:
    """Whether a label-pair score (core/metric_codes.mojo CLUSTER_OP_*) reads the mutual information."""
    return not (operation == CLUSTER_OP_RAND or operation == CLUSTER_OP_ADJUSTED_RAND
                or operation == CLUSTER_OP_FOWLKES_MALLOWS)


def pair_forms_run(route: MetricRoute, first: Int, second: Int, n: Int, ka: Int, kb: Int, information: Bool,
                   tables: List[List[Int32]]) raises -> PairForms:
    """The forms of two clusterings of many classes (`pairs_listed`), of the n int32 codes `first` and `second` into ka and
    kb classes (`tables`: the class tables that make those codes of the words there; none: they are the codes): one program,
    a few words home."""
    var plan = MetricProgramPlan()
    var at = pair_list_stages(plan, n, ka, kb, information, False, False)[0]
    if len(tables) > 0:
        plan = side_mapped(plan, 0, n, tables)
    var addresses: List[Int] = [first, second]
    var sizes: List[Int] = [n, n]
    var arena = metric_inputs_run(route, plan, addresses, sizes)
    return PairForms(arena.i64(at + PAIR_P), arena.i64(at + PAIR_P + 2), arena.i64(at + PAIR_P + 4),
                     arena.i64(at + PAIR_P + 6), arena.f64(at + PAIR_E), arena.f64(at + PAIR_E + 2),
                     arena.f64(at + PAIR_MI) if information else 0.0)


def pair_form_score(forms: PairForms, operation: Int, n: Int, beta: Float64) raises -> Float64:
    """One label-pair score of `n` rows, by the cluster table's own last operations (metrics/impl: rand_index.mojo,
    sf_epilogue_core.mojo `ari_value`, fowlkes_mallows.mojo, homogeneity_score.mojo, v_measure_compose.mojo)."""
    if operation == CLUSTER_OP_RAND:
        return Float64((forms.apart + forms.both) // 2) / Float64(n * (n - 1) // 2) if n > 1 else 1.0
    if operation == CLUSTER_OP_ADJUSTED_RAND:
        var one = forms.first + forms.both
        var other = forms.second + forms.both
        if one == 0 and other == 0:  # every row a class of its own in both
            return 1.0
        return bitcast[DType.float64](ari_value(forms.both // 2, one // 2, other // 2, n))
    if operation == CLUSTER_OP_FOWLKES_MALLOWS:
        if forms.both == 0:
            return 0.0
        var both = Float64(forms.both)
        return dsqrt64(both / Float64(forms.second + forms.both)) * dsqrt64(both / Float64(forms.first + forms.both))
    # (scikit-learn's np.clip(mi, 0.0, None))
    var information = forms.information if forms.information > 0.0 else 0.0
    if operation == CLUSTER_OP_MUTUAL_INFO:
        return information
    var homogeneity = information / forms.entropy_first if forms.entropy_first != 0.0 else 1.0
    if operation == CLUSTER_OP_HOMOGENEITY:
        return homogeneity
    var completeness = information / forms.entropy_second if forms.entropy_second != 0.0 else 1.0
    if operation == CLUSTER_OP_COMPLETENESS:
        return completeness
    if operation != CLUSTER_OP_V_MEASURE:
        raise Error("RuntimeError: unknown label-pair metric " + String(operation))
    return v_measure_from(homogeneity, completeness, beta)


def cluster_listed_run(route: MetricRoute, operation: Int, truth: Int, pred: Int, n: Int, k: Int,
                       beta: Float64) raises -> Float64:
    """THE TYPED RUN of a label-pair score over two clusterings of many classes (`pairs_listed`), given as `cluster_mi_run`'s
    are: n int32 class codes in 0 .. k-1 each, mapped to their own sorted classes."""
    var held = List[Int]()
    var tables = side_own_classes(route, [truth, pred], n, k, held)
    var forms = pair_forms_run(route, truth, pred, n, held[0], held[1], _pair_information(operation), tables)
    return pair_form_score(forms, operation, n, beta)


# ---------------------------------------------------------------- the public clustering comparisons' RUN
# (lane typed-core-L8, wave 4b, 2026-12-04.) THE ONE BODY of contingency_matrix,
# pair_confusion_matrix, normalized_mutual_info_score and
# adjusted_mutual_info_score (bindings/metrics_exp_cluster_door.mojo, whose
# `_contingency` built and ran this program): `contingency_stages` over the
# two clusterings' codes, run for the entry core/metrics_cluster_entry.mojo,
# then the door's PACK words: the counts (or the eps matrix), the pair
# confusion, or the NMI / AMI finish. Same stages, same words: no value change.

comptime CLU_CONTINGENCY = 0   # contingency_matrix: C (int64) or, with eps, F (binary64), ka x kb
comptime CLU_PAIR = 1          # pair_confusion_matrix: P, 2 x 2 int64
comptime CLU_NMI = 2           # normalized_mutual_info_score
comptime CLU_AMI = 3           # adjusted_mutual_info_score
comptime CLU_CH = 4            # calinski_harabasz_score (wave 4c)
comptime CLU_DB = 5            # davies_bouldin_score (wave 4c)
comptime CLU_PROGRAMS = 6
#: `cl_epi`'s units (the door's `_CL_*`).
comptime _CLU_CENT = 0
comptime _CLU_CH_ROW = 1
comptime _CLU_CH_FIN = 2
comptime _CLU_DB_DIST = 3
comptime _CLU_DB_FIN = 4
#: the most cells (max(ka, kb)^2) of contingency_stages' table; more classes take pair_list_stages (`pairs_listed`)
comptime CLU_MAX_CELLS = 16777216


def _clu_words(arena: MetricArenaOwner, off: Int, words: Int, dst: Int):
    """`words` raw arena words from `off` to `dst` (`metric_arena_array`'s copy)."""
    if words > 0 and dst:
        unsafe_memcpy(dest=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=dst),
                      src=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=arena.base() + 4 * off),
                      count=words)


def cluster_request_run(route: MetricRoute, program: Int, a: Int, b: Int, n: Int, ka: Int, kb: Int, has_eps: Bool,
                        eps: Float64, method: Int, slots: List[Int], value: Int, array: Int) raises:
    """One clustering comparison over the codes `a` and `b` (n int32 each,
    into ka and kb sorted classes; ignored where `slots` names a resident
    slot): CLU_CONTINGENCY / CLU_PAIR write their matrix's raw words to
    `array`; CLU_NMI / CLU_AMI the score (`method` the average: 0 min,
    1 geometric, 2 arithmetic, 3 max) as one binary64 at `value`."""
    var plan = MetricProgramPlan()
    if program == CLU_CH or program == CLU_DB:
        # `a` the rows X (n x ka float32), `b` the codes into kb classes
        var res = cluster_score_stages(plan, n, ka, kb, program == CLU_DB)
        # the input words on the stack (lane R1-FUN, wave 7: two Lists per call before)
        var x_addresses: Array[Int, 2] = [a, b]
        var x_sizes: Array[Int, 2] = [n * ka, n]
        var x_arena = metric_slots_run_words(route, plan, Int(x_addresses.unsafe_ptr()), Int(x_sizes.unsafe_ptr()), 2,
                                             slots)
        _ = x_addresses
        _ = x_sizes
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=value)[] = x_arena.f64(res)
        return
    # the input words on the stack (lane R1-FUN, wave 7: two Lists per call before)
    var addresses: Array[Int, 2] = [a, b]
    var sizes: Array[Int, 2] = [n, n]
    var scored = program == CLU_NMI or program == CLU_AMI
    var at = (0, 0, 0)  # a score's words
    var from_at = 0  # a matrix' words, and how many
    var words = 8
    if scored:
        at = _mi_stages(plan, n, ka, kb, program == CLU_AMI)
    elif pairs_listed(n, ka, kb):
        if program == CLU_CONTINGENCY:
            var pairs = _listed_run(route, plan, Int(addresses.unsafe_ptr()), Int(sizes.unsafe_ptr()), n, ka, kb, slots)
            _ = addresses
            _ = sizes
            _pairs_scattered(pairs, ka, kb, has_eps, eps, array)
            return
        from_at = pair_list_stages(plan, n, ka, kb, False, False, False)[0] + PAIR_P
    else:
        var r = contingency_stages(plan, n, ka, kb, has_eps, eps, False, False)
        from_at = r.P
        if program == CLU_CONTINGENCY:
            from_at = r.F if has_eps else r.C
            words = 2 * ka * kb
    var arena = metric_slots_run_words(route, plan, Int(addresses.unsafe_ptr()), Int(sizes.unsafe_ptr()), 2, slots)
    _ = addresses
    _ = sizes
    if not scored:
        _clu_words(arena, from_at, words, array)
        return
    var score = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=value)
    if program == CLU_AMI:
        score[] = ami_finish(arena.f64(at[1]), arena.f64(at[2]), arena.f64(at[0]), arena.f64(at[0] + 2), method)
    else:
        score[] = nmi_finish(arena.f64(at[1]), arena.f64(at[0]), arena.f64(at[0] + 2), method)


struct ListedPairs(Movable):
    """The pairs of classes that hold a row: their first classes, second classes and counts, by first class, then by
    second."""
    var rows: List[Int32]
    var cols: List[Int32]
    var counts: List[Int32]

    def __init__(out self, count: Int):
        self.rows = List[Int32](unsafe_uninit_length=count)
        self.cols = List[Int32](unsafe_uninit_length=count)
        self.counts = List[Int32](unsafe_uninit_length=count)


def _listed_run(route: MetricRoute, mut plan: MetricProgramPlan, addresses_at: Int, sizes_at: Int, n: Int, ka: Int,
                kb: Int, slots: List[Int]) raises -> ListedPairs:
    """`pair_list_stages`' list, brought home (as many words as it has pairs)."""
    var at = pair_list_stages(plan, n, ka, kb, False, False, True)
    var arena = metric_slots_run_words(route, plan, addresses_at, sizes_at, 2, slots)
    var words = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=arena.base())
    var count = Int(words[unsafe_offset=at[0] + PAIR_COUNT])
    var pairs = ListedPairs(count)
    unsafe_memcpy(dest=pairs.rows.unsafe_ptr(), src=words.unsafe_offset(at[1]), count=count)
    unsafe_memcpy(dest=pairs.cols.unsafe_ptr(), src=words.unsafe_offset(at[1] + n), count=count)
    unsafe_memcpy(dest=pairs.counts.unsafe_ptr(), src=words.unsafe_offset(at[1] + 2 * n), count=count)
    _ = arena^  # read through its address above
    return pairs^


def cluster_pairs_run(route: MetricRoute, a: Int, b: Int, n: Int, ka: Int, kb: Int) raises -> ListedPairs:
    """The pairs of classes that hold a row, of the codes `a` and `b` (n int32 each): contingency_matrix(sparse=True) of many
    classes (`pairs_listed`)."""
    var plan = MetricProgramPlan()
    var addresses: Array[Int, 2] = [a, b]
    var sizes: Array[Int, 2] = [n, n]
    var pairs = _listed_run(route, plan, Int(addresses.unsafe_ptr()), Int(sizes.unsafe_ptr()), n, ka, kb, List[Int]())
    _ = addresses
    _ = sizes
    return pairs^


def _pairs_scattered(pairs: ListedPairs, ka: Int, kb: Int, has_eps: Bool, eps: Float64, array: Int):
    """The asked matrix of every pair of classes at `array` (int64, or binary64 with eps) from the listed ones: 0 or eps
    everywhere, split over the host's cores, then the listed cells."""
    var counts = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=array)
    var shares = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=array)

    def empty(i: Int) {imm counts, imm shares, imm kb, imm has_eps, imm eps}:
        for j in range(i * kb, i * kb + kb):  # row i
            if has_eps:
                shares.unsafe_store(j, eps)
            else:
                counts.unsafe_store(j, Int64(0))

    host_items(empty, ka, ka * kb)
    for e in range(len(pairs.counts)):  # the listed cells, at most one a row of the labels
        var at = Int(pairs.rows[e]) * kb + Int(pairs.cols[e])
        if has_eps:
            shares.unsafe_store(at, Float64(pairs.counts[e]) + eps)
        else:
            counts.unsafe_store(at, Int64(pairs.counts[e]))


def cluster_score_stages(mut plan: MetricProgramPlan, n: Int, d: Int, k: Int, db: Bool) raises -> Int:
    """`_cluster_score_run`'s program (bindings/metrics_exp_cluster_door.mojo
    built it there until wave 4c) over its inputs X (n x d float32) and the
    label codes (n int32 into k classes), in that order: the centroids, the
    row distances, then the Davies-Bouldin or the Calinski-Harabasz
    epilogue. The binary64 result slot. Same stages in the same order."""
    var X0 = plan.input(n * d)
    var L = plan.input(n)
    var g = plan.group64(L, n, k, X0, d, MX_NONE, d)
    var off = g[0]
    var sums = g[1]
    var C32 = plan.scratch(k * d)
    var CB = plan.scratch(2 * k * d)
    plan.stage_op("cl_epi", k * d, [_CLU_CENT, off, sums, k, d, C32, CB])
    var dist = plan.scratch(n)
    plan.stage_op("row_centroid_dist", n, [X0, d, L, C32, dist, 1 if db else 0])
    var per = plan.group64(L, n, k, dist, MX_NONE)[1]
    var res = plan.want(plan.alloc(2), 2, -1, 1)
    if db:
        var D = plan.scratch(2 * k * k)
        plan.stage_op("cl_epi", k * k, [_CLU_DB_DIST, CB, k, d, D])
        plan.stage_op("cl_epi", 1, [_CLU_DB_FIN, off, per, D, k, res])
    else:
        var zero = plan.scratch(n)
        plan.stage_op("pair_key", n, [0, 0, zero, 1, 2])
        var gsum = plan.group64(zero, n, 1, X0, d, MX_NONE, d)[1]
        var inner = plan.scratch(2 * k)
        plan.stage_op("cl_epi", k, [_CLU_CH_ROW, CB, gsum, n, d, k, inner])
        plan.stage_op("cl_epi", 1, [_CLU_CH_FIN, off, inner, per, n, k, res])
    return res
