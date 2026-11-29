# SPDX-License-Identifier: Apache-2.0
"""The door of `rank_genes_groups(X, groupby, method, reference, tie_correct, corr_method, device, n_genes,
rankby_abs, pts, groups, kwds)` (audit-api 2026-11-29: Scanpy's names, `groupby` the labels, `groups` the subset)
(lane sc-stats-1, 2026-11-28), reached from bindings/prep_owner_native_door.mojo. `kwds` (lane ref-gaps-1) is
Scanpy's `**kwds`, read only by method='logreg', which this door hands whole to the composition host
(bindings/prep_rank_logreg_door.mojo); any other method refuses a non-empty `kwds`.

UNPACK: the method words, the group labels as int32 codes (`classical_encode_labels`, f_classif's encoder: the
group labels sorted as `classes`), the reference group's code, X as dense float32 rows (`xprep_values`) or as CSR
(any object holding CSR buffers `indptr`, `indices`, `data` and `shape`, read as attributes; nothing of SciPy is
imported or called). RUN: ONE x_prep program (bindings/prep_markers_run.mojo `marker_stage`, the units of
x_prep/markers.mojo): X and the codes go to the device once, the blocks of genes are stages over one reused
device block, and the stages over the whole result (the row-major results and the sorted layout) read the blocks'
results on the device; then the float64 p-values and adjusted p-values on the host (`_marker_pvalues`, lane
stats-kit-2: core/tails64.mojo and core/padjust64.mojo, as Scanpy's float64 ones). PACK: a dict with Scanpy's
`rank_genes_groups` result names: per result row (group) the genes by score descending, a tie by the lower gene index (`names`, the gene
indices), with the scores (float32), p-values and adjusted p-values (float64) and log fold changes (float32).
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_contains, py_setitem, py_get
from bindings.classical_arrays_door import classical_typed, classical_address
from core.code_counts import codes_first_small_group_of
from bindings.scaler_native_door import _ptr
from bindings.scaler_lifecycle_native_door import _entries
from bindings.classical_labels_door import classical_encode_labels
from bindings.prep_scprep_native_door import _SpX
from bindings.prep_scprep_run import sp_chunk_width
from bindings.prep_encode_native_door import EncProg, _take2, _default_mode
from bindings.family_common_array_pack import _xc_array
from providers.python.x_cluster_out_pyapi_pack import _py_array
from bindings.prep_markers_run import MarkerRun, marker_stage, marker_rows_out, MARKER_WILCOXON, MARKER_T_TEST
from bindings.prep_markers_run import MARKER_T_TEST_OV
from core.host_parallel import host_parallelize
from core.tails64 import normal_p, student_p, TAIL_TWO_SIDED
from core.padjust64 import padjust_set, ADJ_BH, ADJ_BONFERRONI

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


def _text(value: PythonObject, name: String, choices: String, b: PythonObject) raises -> String:
    # `b`: the builtins module the call admitted (prep_rank_genes_call).
    if py_type(value) is not b.str:
        raise Error("ValueError: rank_genes_groups: " + name + " must be one of " + choices)
    return String(value)


def _arena(ran: PythonObject) raises -> Int:
    """The address of a run's host arena (`_word`'s read, bindings/prep_encode_native_door.mojo)."""
    return Int(py=ran[0][1])


def prep_rank_genes_call(args: PythonObject, context: PythonObject, base: PythonObject) raises -> PythonObject:
    # UNPACK
    # One admission of each module for the call (tools/check_admitted_call.py),
    # passed to the helpers; `array` is admitted after the last run.
    # `base` (lane ref-gaps-1): the encode owner's own context (`context` is the call's device context); read
    # only by method='logreg'.
    var mods = NativeModules()
    var b = mods.module("builtins")
    var method_name = _text(args[2], "method", "'wilcoxon', 't-test', 't-test_overestim_var', 'logreg'", b)
    var method: Int
    if method_name == "wilcoxon":
        method = MARKER_WILCOXON
    elif method_name == "t-test":
        method = MARKER_T_TEST
    elif method_name == "t-test_overestim_var":
        # lane sc-cyto-1: after the older words (their callers do the same compares as before)
        method = MARKER_T_TEST_OV
    elif method_name == "logreg":
        # lane ref-gaps-1: Scanpy's multinomial logistic regression, whose scores are its coefficients, runs on
        # the composition host (bindings/prep_rank_logreg_door.mojo), the binary holding the LogisticRegression
        # member: the whole call is handed there once, with the encode owner's context (after the older words,
        # so no older method pays this test).
        var composition = py_get(base, PythonObject("prep_composition_entry"))
        if composition is None:
            raise Error("ImportError: mojolearn: rank_genes_groups(method='logreg') needs the composition host, "
                        "which is not connected in this installation")
        return py_call(composition, PythonObject(None), PythonObject("rank_genes_groups"), args, base)
    else:
        raise Error("ValueError: rank_genes_groups: method must be 'wilcoxon' or 't-test' (or 't-test_overestim_var' "
                    "or 'logreg'), got '" + method_name + "'")
    if Int(py=py_call(b.len, args[11])) != 0:
        # Scanpy passes **kwds to LogisticRegression; another method has no use for them (never silently ignored)
        raise Error("TypeError: rank_genes_groups: keyword arguments are passed to LogisticRegression and are read "
                    "only with method='logreg'; got " + String(py_call(b.str, py_call(b.list, args[11]))))
    var corr = _text(args[5], "corr_method", "'benjamini-hochberg', 'bonferroni'", b)
    if corr != "benjamini-hochberg" and corr != "bonferroni":
        raise Error("ValueError: rank_genes_groups: corr_method must be 'benjamini-hochberg' or 'bonferroni', got '"
                    + corr + "'")
    var tie_correct = Bool(py=py_call(b.bool, args[4]))
    var labels = classical_encode_labels(args[1], context)
    var classes = labels.classes
    var k = Int(py=py_call(b.len, classes))
    var reference = -1
    var ref_word = args[3]
    if not (py_type(ref_word) is b.str and String(ref_word) == "rest"):
        for g in range(k):  # small-loop(classes: the group labels, admission of the reference)
            if py_contains(Python.tuple(classes[g]), ref_word):
                reference = g
                break
        if reference < 0:
            raise Error("ValueError: rank_genes_groups: reference must be 'rest' or one of the groups")
    if k < 2:
        raise Error("ValueError: rank_genes_groups: groupby must hold at least two different labels")
    var mode = _default_mode(context)
    var entries = _entries(mode, context)
    var x = _SpX(args[0], entries, b, context)
    var n = x.n
    var d = x.d
    if labels.n != n:
        raise Error("ValueError: rank_genes_groups: X has " + String(n) + " rows but groupby has "
                    + String(labels.n) + " labels")
    if d < 1:
        raise Error("ValueError: rank_genes_groups: X must have at least one gene (column)")
    var ko = marker_rows_out(k, reference)
    # lane sc-cyto-2 (2026-11-29): Scanpy's n_genes, rankby_abs, pts and groups (args[10]), each read once
    # per call, outside every loop (Amendment 2). The program computes every group; the subset and n_genes are a
    # selection of the finished, sorted rows in PACK, so a caller that passes none of them pays four reads.
    var n_genes = d
    if args[7] is not None:
        if py_type(args[7]) is not b.int:
            raise Error("ValueError: rank_genes_groups: n_genes must be None or a positive integer")
        n_genes = Int(py=args[7])
        if n_genes < 1:
            raise Error("ValueError: rank_genes_groups: n_genes must be None or a positive integer, got "
                        + String(n_genes))
        if n_genes > d:
            n_genes = d
    var rankby_abs = Bool(py=py_call(b.bool, args[8]))
    var want_pts = Bool(py=py_call(b.bool, args[9]))
    # the result rows kept, in Scanpy's order (api-gaps-sc 2026-11-29): every row ascending for 'all', else the
    # subset's labels in the order given (scanpy tools/_rank_genes_groups.py / _utils/__init__.py:852-875
    # `select_groups` appends the groups in the caller's order), a repeated label once, the reference not tested.
    # pts_rows: the groups of Scanpy's `pts` frame, its `groups_order`: the kept rows' groups, and with a reference
    # group that group too (every group for 'all', the reference in label order; for a subset where it is
    # listed, else last: `groups_order += [reference]`, scanpy tools/_rank_genes_groups.py:820-821; the frame at :876-881).
    var keep = List[Int]()
    var pts_rows = List[Int]()
    var in_order = True
    var seen = List[Bool]()  # the listed groups (a subset only; empty for 'all')
    var subset = args[10]
    if py_type(subset) is b.str and String(subset) == "all":
        for j in range(ko):  # small-loop(rows: the result rows, admission of the subset)
            keep.append(j)
        if want_pts:
            for g in range(k):  # small-loop(classes: every group is a pts group, the reference too)
                pts_rows.append(g)
    else:
        if py_type(subset) is not b.list and py_type(subset) is not b.tuple:
            raise Error("ValueError: rank_genes_groups: groups must be 'all' or a list of group labels")
        var chosen = subset
        seen = List[Bool](length=k, fill=False)
        for i in range(len(chosen)):  # small-loop(the subset's labels, in the caller's order: each must be a group)
            var found = -1
            for g in range(k):  # small-loop(classes)
                if py_contains(Python.tuple(classes[g]), chosen[i]):
                    found = g
                    break
            if found < 0:
                raise Error("ValueError: rank_genes_groups: groups names a label that is not a group")
            if seen[found]:
                continue
            seen[found] = True
            pts_rows.append(found)
            if found != reference:
                var j = found if reference < 0 or found < reference else found - 1
                if len(keep) > 0 and j < keep[len(keep) - 1]:
                    in_order = False
                keep.append(j)
        if reference >= 0 and not seen[reference]:
            pts_rows.append(reference)
        if len(keep) == 0:
            raise Error("ValueError: rank_genes_groups: groups leaves no group to test (the reference is "
                        "not tested)")
        if reference >= 0:
            seen[reference] = True
    # the group sizes, counted from the codes before any program is built or run (core/code_counts.mojo, one
    # pass split across the host cores): the refusal comes before the work. As Scanpy's, only the groups the
    # result uses are refused (the selected ones and the reference; scanpy tools/_rank_genes_groups.py:217-227):
    # a one-cell group outside a subset only joins the rest (its own statistics, computed, are never read).
    var small = codes_first_small_group_of(Int(py=classical_address(labels.codes)), n, k, 2, seen)
    if small >= 0:
        raise Error("ValueError: rank_genes_groups: could not calculate statistics for group "
                    + String(py_call(b.str, classes[small])) + " since it holds fewer than two cells")
    var kept = len(keep)
    # RUN: ONE program (bindings/prep_markers_run.mojo `marker_stage`). X and the codes go to the device once;
    # the gene blocks (a memory bound, `sp_chunk_width`) are its stages over one reused device block and their
    # results stay on the device until the sorted result below is read.
    var fin = EncProg()
    var xin = x.own(fin)
    var codes_owner = fin.own(labels.codes, n)
    var final_plan = marker_stage(fin.prog, MarkerRun(xin^, k, reference, codes_owner, method, tie_correct,
                                                      corr == "bonferroni", rankby_abs, want_pts))
    var ran_final = fin.run(entries, context)
    var arena = _arena(ran_final)
    var names_at = final_plan.names
    var total = ko * d
    # the float64 p-values and adjusted p-values of every row (lane stats-kit-2), before any row selection: the
    # adjustment runs over all d genes of a row, as Scanpy's
    var pv64 = List[Float64](length=total, fill=0.0)
    var adj64 = List[Float64](length=total, fill=0.0)
    _marker_pvalues(arena, names_at + total, names_at + 2 * total, ko, d, method == MARKER_WILCOXON,
                    corr == "bonferroni", _F64P(unsafe_from_address=Int(pv64.unsafe_ptr())),
                    _F64P(unsafe_from_address=Int(adj64.unsafe_ptr())))
    # PACK
    var block = total
    if kept != ko or n_genes != d or not in_order:
        # the kept rows' first n_genes words of the five blocks (names, then the four value blocks), moved forward
        # into one contiguous kept x n_genes block each (every word lands at or before where it was read)
        _compact_rows(arena + 4 * names_at, 5, ko, d, keep, n_genes, in_order)
        block = kept * n_genes
    var names = Python.list()
    for i in range(kept):  # small-loop(rows: the group labels of the result rows)
        var j = keep[i]
        var g = j if reference < 0 or j < reference else j + 1
        _ = names.append(classes[g])
    var result = Python.dict()
    py_setitem(result, "groups", names)
    var name_words = _I32P(unsafe_from_address=arena + 4 * names_at)
    mods.released()  # the runs above may have released the GIL: re-check on this request
    var flat = _py_array(mods.module("array"), "i", name_words.bitcast[UInt8](), block * 4)
    py_setitem(result, "names", _xc_array(flat, Python.tuple(kept, n_genes), "<i4", "i", context))
    py_setitem(result, "scores", _take2(ran_final, names_at + block, kept, n_genes, context))
    py_setitem(result, "pvals", _f64_rows(pv64, d, keep, n_genes, context, mods))
    py_setitem(result, "pvals_adj", _f64_rows(adj64, d, keep, n_genes, context, mods))
    py_setitem(result, "logfoldchanges", _take2(ran_final, names_at + 4 * block, kept, n_genes, context))
    if want_pts:
        # the K x d fractions per group, then per rest: the rows of Scanpy's pts groups (pts_rows above: the result
        # rows' groups, and with a reference group that group too), gene columns in order
        var np_ = len(pts_rows)
        var pts_sorted = True
        var pts_names = Python.list()
        for i in range(np_):  # small-loop(the pts groups: their labels and whether they ascend)
            if i > 0 and pts_rows[i] < pts_rows[i - 1]:
                pts_sorted = False
            _ = pts_names.append(classes[pts_rows[i]])
        _compact_rows(arena + 4 * final_plan.pts, 2, k, d, pts_rows, d, pts_sorted)
        py_setitem(result, "pts", _take2(ran_final, final_plan.pts, np_, d, context))
        py_setitem(result, "pts_groups", pts_names)
        if reference < 0:
            py_setitem(result, "pts_rest", _take2(ran_final, final_plan.pts + np_ * d, np_, d, context))
    _ = ran_final
    _ = fin^
    _ = x^
    _ = labels^
    return result


def _compact_rows(base: Int, blocks: Int, rows: Int, cols: Int, keep: List[Int], width: Int, ascending: Bool):
    """PACK of a row selection (lane sc-cyto-2): `blocks` consecutive blocks of `rows` x `cols` 32-bit words at
    `base`; block b's rows keep[0], keep[1], ..., their first `width` words, written to
    base + (b * len(keep) + i) * width. With `keep` ascending every destination word is at or before its source
    and the copies run forward, so no word is read after it is overwritten. Otherwise (api-gaps-sc: Scanpy's
    subset order, only callers who list their groups out of label order) the rows go through one scratch copy
    of the selection first. Words of the finished result only (rows are groups)."""
    # perf-audit-12: each kept row is one contiguous run of `width` words, moved with one memcpy (a word-by-word
    # loop before); the forward word loop stays only for a row whose source overlaps its destination.
    var w = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=base)
    var kept = len(keep)
    if width < 1 or kept < 1:
        return
    if not ascending:
        var scratch = List[UInt32](length=max(1, blocks * kept * width), fill=0)
        for b in range(blocks):  # small-loop(the result's blocks)
            for i in range(kept):  # small-loop(rows: the kept result rows)
                var src = (b * rows + keep[i]) * cols
                var dst = (b * kept + i) * width
                unsafe_memcpy(dest=scratch.unsafe_ptr() + dst, src=w + src, count=width)
        unsafe_memcpy(dest=w, src=scratch.unsafe_ptr(), count=blocks * kept * width)
        _ = len(scratch)
        return
    for b in range(blocks):  # small-loop(the result's blocks)
        for i in range(kept):  # small-loop(rows: the kept result rows)
            var src = (b * rows + keep[i]) * cols
            var dst = (b * kept + i) * width
            if src == dst:
                continue
            if src - dst >= width:
                unsafe_memcpy(dest=w + dst, src=w + src, count=width)
            else:
                for c in range(width):  # small-loop(an overlapping row's words, a forward move)
                    w.unsafe_store(dst + c, w.unsafe_load(src + c))



#: (row, gene) values per host task of the float64 tails (a few microseconds of series each)
comptime _TAIL_CHUNK = 1024


def _marker_pvalues(arena: Int, scores_at: Int, dof_at: Int, ko: Int, d: Int, wilcoxon: Bool, bonferroni: Bool,
                    pv: _F64P, adj: _F64P):
    """RUN, the documented final small step (lane stats-kit-2): Scanpy's float64 p-values and adjusted p-values of
    the sorted result, from its float32 score words and the t-test's degrees-of-freedom words (x_prep/markers.mojo
    `_rg_score`): the normal two-sided tail of the score (Wilcoxon) or Student's of (score, dof), 1 where the dof
    word is 0 (core/tails64.mojo), chunks of _TAIL_CHUNK (row, gene) values across the host cores; then each row's
    Benjamini-Hochberg (statsmodels' fdr_bh, which Scanpy calls) or Bonferroni over its d genes, one row per task
    (core/padjust64.mojo). O(rows x genes) after the program, never over cells."""
    var total = ko * d

    def tail(i: Int) {imm arena, imm scores_at, imm dof_at, imm total, imm wilcoxon, imm pv}:
        var words = _F32P(unsafe_from_address=arena)
        var lo = i * _TAIL_CHUNK
        var hi = min(total, lo + _TAIL_CHUNK)
        for t in range(lo, hi):  # driver-loop: over one chunk of (row, gene) results (the tested units)
            var s = Float64(words[scores_at + t])
            var pt: Float64
            if wilcoxon:
                pt = normal_p(s, TAIL_TWO_SIDED)
            else:
                var df = Float64(words[dof_at + t])
                pt = student_p(s, df, TAIL_TWO_SIDED) if df > 0.0 else 1.0
            # Scanpy sets a NaN p-value (a NaN score) to 1 before the correction
            pv[t] = pt if pt == pt else 1.0

    host_parallelize(tail, (total + _TAIL_CHUNK - 1) // _TAIL_CHUNK)
    var method = ADJ_BONFERRONI if bonferroni else ADJ_BH

    def row(j: Int) {imm d, imm method, imm pv, imm adj}:
        padjust_set(pv + j * d, 1, d, method, 1.0, adj + j * d, 1, False, False, adj, 0)

    host_parallelize(row, ko)


def _f64_rows(values: List[Float64], d: Int, keep: List[Int], width: Int, context: PythonObject,
              mut mods: NativeModules) raises -> PythonObject:
    """PACK: the kept rows' first `width` values of a rows x d float64 block as a (kept, width) float64 Array."""
    var kept = len(keep)
    # lane audit-devices (2026-11-29): one block copy per kept row (was one append per value); the same values
    var sel = List[Float64](length=max(1, kept * width), fill=0.0)
    for i in range(kept):  # small-loop(rows: the kept result rows, one block copy each)
        unsafe_memcpy(dest=sel.unsafe_ptr() + i * width, src=values.unsafe_ptr() + keep[i] * d, count=width)
    var flat = _py_array(mods.module("array"), "d", sel.unsafe_ptr().bitcast[UInt8](), kept * width * 8)
    return _xc_array(flat, Python.tuple(kept, width), "<f8", "d", context)
