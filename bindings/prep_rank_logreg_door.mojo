# SPDX-License-Identifier: Apache-2.0
"""`rank_genes_groups(X, groups, method='logreg', **kwds)` (lane ref-gaps-1, 2026-11-29): Scanpy's
logistic-regression marker scores, on the composition host (bindings/prep_composition_native_door.mojo), the
binary that already holds every family's member door. The encode owner's rank_genes_groups door
(bindings/prep_markers_native_door.mojo) hands the call here only for the word 'logreg', after its older words.

What Scanpy does (scanpy/tools/_rank_genes_groups.py `_RankGenes.logreg`): ONE multinomial fit,
`LogisticRegression(**kwds).fit(X[mask], codes[mask])`, over the cells of the tested groups (all cells for
groups='all'); each group's scores are its row of `coef_`; with two groups the fit is binary and the ONE result
row is the first group's, scored by `coef_[0]` (the coefficients of the second class, as Scanpy reports them).
No p-values, no log fold changes, no pts: the result holds `groups`, `names` and `scores`.

UNPACK: the words (reference 'rest' only: a logreg fit has no reference group; pts refused: Scanpy computes none),
the labels as int32 codes (`classical_encode_labels`), the tested groups (`group_subset`), X as float32 rows (a
dense input borrowed or cast once; a CSR input densified once over the tested rows, split across the host
cores), then the estimator: ONE unfitted mojolearn.LogisticRegression held in the encode context (made once per
process by python/mojolearn/_prep_encode.py `_rank_logreg_template`), cloned natively from its constructor schema
and given `**kwds` (and `device`) through its compiled set_params, so its own parameter checks and refusals
apply, then admitted as its NATIVE MEMBER (core/member_abi.mojo, glm/logistic_member.mojo). RUN: the member's
one FIT (the family's own QN solver, the GIL released as its door releases it) and the EXPORT of its coef block.
PACK: per result row, the genes by score descending (`rankby_abs`: by |score|), a tie by the lower gene index,
the first `n_genes`; each row sorted on its own host task.

Care: nothing here is reachable from an older rank_genes_groups method or any other composition call: the
encode door forwards only after its older method words, and the composition door tests this operation after
its two estimator kinds.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_get, py_item, py_setitem, py_contains
from bindings.classical_arrays_door import classical_address
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_labels_door import classical_encode_labels
from bindings.admitted_input_unpack import admit_x
from bindings.prep_classify_common_door import is_sparse, _i32_vector
from bindings.prep_native_estimator_door import prep_estimator_plan, prep_estimator_clone, prep_estimator_call
from bindings.member_boundary_door import member_admit_labeled
from bindings.member_class_weight_unpack import member_cw_fill_plan
from bindings.member_fit_notices_pack import member_fit_notices_raise
from bindings.family_common_array_pack import _xc_array
from providers.python.x_cluster_out_pyapi_pack import _py_array
from core.member_abi import (
    MemberMatrix, member_call, member_new, member_free, member_kind_capabilities,
    MEMBER_OP_FIT, MEMBER_OP_EXPORT, MEMBER_BLOCK_COEF, MEMBER_F32, MEMBER_I32,
    MEMBER_CAN_FIT, MEMBER_CAN_EXPORT, MEMBER_CAN_COEF, MEMBER_GIL_FREE, MEMBER_GIL_DOOR,
)
from core.member_notices import member_notices_take
from core.member_families import MEMBER_FAMILY_LOGISTIC
from core.csr_structure_check import csr_structure_code, csr_structure_words, CSR_STRUCTURE_OK
from core.admitted_rows_gather import admitted_gather_rows_f32
from core.rank_logreg_rows import rank_tested_rows, rank_csr_dense, rank_rows_sorted

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: the encode-context keys of the held template (python/mojolearn/_prep_encode.py)
comptime _TEMPLATE_KEY = "rank_genes_logreg_template"
comptime _CONNECT_KEY = "rank_genes_logreg_connect"


def _refuse_text(value: PythonObject, name: String, choices: String, b: PythonObject) raises -> String:
    if py_type(value) is not b.str:
        raise Error("ValueError: rank_genes_groups: " + name + " must be one of " + choices)
    return String(value)


def _template(context: PythonObject) raises -> PythonObject:
    """The one unfitted LogisticRegression of the process (UNPACK). Made at the first logreg call by the encode
    context's glue function, which loads the linear family (its member and plan connection); kept in the context
    afterwards, so every later call reads one key."""
    var held = py_get(context, PythonObject(_TEMPLATE_KEY))
    if held is not None:
        return held
    var connect = py_get(context, PythonObject(_CONNECT_KEY))
    if connect is None:
        raise Error("ImportError: mojolearn: rank_genes_groups(method='logreg') needs mojolearn.LogisticRegression, "
                    "which is not connected in this installation")
    held = py_call(connect)
    py_setitem(context, PythonObject(_TEMPLATE_KEY), held)
    return held



def prep_rank_logreg_call(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The logreg form of rank_genes_groups (module note). `args` is the public tuple (X, groups, method,
    reference, tie_correct, corr_method, device, n_genes, rankby_abs, pts, group_subset, kwds); `context` the
    encode owner's own."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    classical_connect_numpy(context)
    var ref_word = args[3]
    if not (py_type(ref_word) is b.str and String(ref_word) == "rest"):
        raise Error("ValueError: rank_genes_groups: method='logreg' fits one multinomial model over the cells and "
                    "takes no reference group; use reference='rest'")
    # Scanpy computes no p-values for logreg, so corr_method and tie_correct change nothing; corr_method is still
    # checked in the words of the other methods.
    var corr = _refuse_text(args[5], "corr_method", "'benjamini-hochberg', 'bonferroni'", b)
    if corr != "benjamini-hochberg" and corr != "bonferroni":
        raise Error("ValueError: rank_genes_groups: corr_method must be 'benjamini-hochberg' or 'bonferroni', got '"
                    + corr + "'")
    if Bool(py=py_call(b.bool, args[9])):
        raise Error("ValueError: rank_genes_groups: pts=True is not offered with method='logreg' (Scanpy's logreg "
                    "returns no pts); use method='wilcoxon' or 't-test' for the fractions")
    var labels = classical_encode_labels(args[1], context)
    var classes = labels.classes
    var k = Int(py=py_call(b.len, classes))
    if k < 2:
        raise Error("ValueError: rank_genes_groups: groups must hold at least two different labels")
    # the tested groups (Scanpy's `groups`): their cells are the fit's cells
    var remap = List[Int32](length=k, fill=Int32(-1))
    var tested = Python.list()
    var subset = args[10]
    var all_groups = py_type(subset) is b.str and String(subset) == "all"
    if not all_groups:
        if py_type(subset) is not b.list and py_type(subset) is not b.tuple:
            raise Error("ValueError: rank_genes_groups: group_subset must be 'all' or a list of group labels")
        for i in range(len(subset)):  # small-loop(the subset's labels: each must be a group)
            var found = False
            for g in range(k):  # small-loop(classes)
                if py_contains(Python.tuple(classes[g]), subset[i]):
                    found = True
                    break
            if not found:
                raise Error("ValueError: rank_genes_groups: group_subset names a label that is not a group")
    var kc = 0
    for g in range(k):  # small-loop(classes: the tested groups in label order)
        if all_groups or py_contains(subset, classes[g]):
            remap[g] = Int32(kc)
            kc += 1
            _ = tested.append(classes[g])
    if kc < 2:
        raise Error("ValueError: rank_genes_groups: cannot perform logistic regression on a single cluster; "
                    "group_subset must name at least two groups")
    var n_genes_word = args[7]
    var rankby_abs = Bool(py=py_call(b.bool, args[8]))
    # X: dense float32 rows (borrowed or cast once) or CSR buffers
    var source = args[0]
    var sparse = is_sparse(source) or Bool(py=py_call(b.hasattr, source, PythonObject("indptr")))
    var n = 0
    var d = 0
    var dense = PythonObject(None)
    var indptr = PythonObject(None)
    var indices = PythonObject(None)
    var data = PythonObject(None)
    var nnz = 0
    if sparse:
        if (Bool(py=py_call(b.hasattr, source, PythonObject("format")))
                and String(py_call(b.str, py_call(b.getattr, source, PythonObject("format")))) != "csr"):
            raise Error("TypeError: rank_genes_groups input must be in CSR form (csr_matrix or csr_array); convert "
                        "it with .tocsr() first")
        var shape = py_call(b.getattr, source, PythonObject("shape"))
        n = Int(py=py_call(b.int, shape[0]))
        d = Int(py=py_call(b.int, shape[1]))
        indptr = _i32_vector(py_call(b.getattr, source, PythonObject("indptr")), "indptr", context)
        indices = _i32_vector(py_call(b.getattr, source, PythonObject("indices")), "indices", context)
        if Int(py=indptr.size) != n + 1:
            raise Error("ValueError: the CSR indptr must hold n_samples + 1 offsets")
        nnz = Int(py=indices.size)
        if nnz > 0:
            data = admit_x(py_call(b.getattr, source, PythonObject("data")), 1, "data", context)
            if Int(py=py_call(b.len, data)) != nnz:
                raise Error("ValueError: a CSR input's data and indices differ in length")
        var structure = csr_structure_code(Int(py=classical_address(indptr)),
                                           Int(py=classical_address(indices)) if nnz > 0 else 0, n, d, nnz)
        if structure != CSR_STRUCTURE_OK:
            raise Error("ValueError: " + csr_structure_words(structure, n, d, nnz))
    else:
        dense = admit_x(source, 2, "X", context)
        n = Int(py=dense.shape[0])
        d = Int(py=dense.shape[1])
    if labels.n != n:
        raise Error("ValueError: rank_genes_groups: X has " + String(n) + " rows but groups has "
                    + String(labels.n) + " labels")
    if d < 1:
        raise Error("ValueError: rank_genes_groups: X must have at least one gene (column)")
    var n_genes = d
    if n_genes_word is not None:
        if py_type(n_genes_word) is not b.int:
            raise Error("ValueError: rank_genes_groups: n_genes must be None or a positive integer")
        n_genes = Int(py=n_genes_word)
        if n_genes < 1:
            raise Error("ValueError: rank_genes_groups: n_genes must be None or a positive integer, got "
                        + String(n_genes))
        if n_genes > d:
            n_genes = d
    # the fit's cells: every cell, or the tested groups' (gathered once)
    var codes_address = Int(py=classical_address(labels.codes))
    var rows = List[Int32]()
    var sub_codes = List[Int32]()
    var m = n
    var y_address = codes_address
    if kc != k:
        rank_tested_rows(codes_address, n, remap, rows, sub_codes)
        m = len(rows)
        y_address = Int(sub_codes.unsafe_ptr())
    var block = List[Float32]()
    var x_address = 0
    if sparse:
        block = List[Float32](length=m * d, fill=Float32(0))
        if nnz > 0:
            rank_csr_dense(Int(py=classical_address(indptr)), Int(py=classical_address(indices)),
                       Int(py=classical_address(data)), d, Int(rows.unsafe_ptr()) if kc != k else 0, m,
                       Int(block.unsafe_ptr()))
        x_address = Int(block.unsafe_ptr())
    elif kc != k:
        block = List[Float32](length=m * d, fill=Float32(0))
        # the member refuses a non-finite X itself (MEMBER_CAN_TEST_ROWS): the gather's finite flag is not read
        _ = admitted_gather_rows_f32[DType.int32](Int(py=classical_address(dense)), n, d, Int(rows.unsafe_ptr()), m,
                                                  Int(block.unsafe_ptr()))
        x_address = Int(block.unsafe_ptr())
    else:
        x_address = Int(py=classical_address(dense))
    # the estimator: the held template cloned natively, given **kwds and device by its compiled set_params
    var template = _template(context)
    var est = prep_estimator_clone(template, context)
    var params = py_call(b.dict, args[11])
    if args[6] is not None:
        if py_contains(params, PythonObject("device")):
            raise Error("TypeError: rank_genes_groups: device is given twice (as device and in the keyword "
                        "arguments for LogisticRegression)")
        py_setitem(params, PythonObject("device"), args[6])
    if len(params) > 0:
        _ = prep_estimator_call(est, "set_params", Python.tuple(params), context)
    var plan = prep_estimator_plan(est, context)
    if plan is None or py_get(plan, PythonObject("member")) is None:
        raise Error("ImportError: mojolearn: rank_genes_groups(method='logreg'): LogisticRegression has no "
                    "connected native member in this installation")
    var member_context = plan["context"]
    var fields = py_call(plan["fields_get"], est, py_type(est))
    var owner = member_admit_labeled(est, fields, plan, member_context, b, tested)
    if not owner.published or owner.plan.family != MEMBER_FAMILY_LOGISTIC:
        raise Error("ImportError: mojolearn: rank_genes_groups(method='logreg'): LogisticRegression has no "
                    "connected native member in this installation")
    if not member_cw_fill_plan(owner.plan, est, fields, tested, member_context, b):
        raise Error("RuntimeError: mojolearn: rank_genes_groups: LogisticRegression's class_weight table was left "
                    "incomplete over the tested groups")
    owner.plan.classes = kc
    var mask = member_kind_capabilities(owner.plan)
    if (mask & (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_COEF)) != (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT
                                                                           | MEMBER_CAN_COEF):
        raise Error("ImportError: mojolearn: rank_genes_groups(method='logreg'): the LogisticRegression member "
                    "does not export its coefficients")
    var release = (mask & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) != 0
    # RUN: the member's one fit and its coefficient block
    var targets = 1 if kc == 2 else kc
    var coef = List[Float32](length=targets * d, fill=Float32(0))
    var notices = List[Float64]()
    var call = member_new(owner.plan)
    try:
        call.x = MemberMatrix(x_address, m, d)
        call.y = MemberMatrix(y_address, m, 1, MEMBER_I32)
        call.classes = kc
        if release:
            with GILReleased(Python()):
                _ = member_call(owner.plan.member, MEMBER_OP_FIT, call)
        else:
            _ = member_call(owner.plan.member, MEMBER_OP_FIT, call)
        member_notices_take(owner.plan, call.state, notices)
        call.block = MEMBER_BLOCK_COEF
        call.flags = 0
        _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, call)
        var view = call.dst
        if view.cols != d or view.rows != targets or not view.dense_host(MEMBER_F32):
            raise Error("RuntimeError: mojolearn: rank_genes_groups: the LogisticRegression member exported "
                        + String(view.rows) + " x " + String(view.cols) + " coefficients, expected "
                        + String(targets) + " x " + String(d))
        unsafe_memcpy(dest=coef.unsafe_ptr(), src=_F32P(unsafe_from_address=view.data), count=targets * d)
    finally:
        member_free(owner.plan, call)
    _ = len(block)  # the fit's X lives until the fit returned
    _ = len(sub_codes)
    _ = len(rows)
    _ = dense
    _ = data
    _ = indptr
    _ = indices
    member_fit_notices_raise(notices, member_context)
    # PACK: Scanpy's rows (two groups: ONE row, the first group's, scored by coef_[0])
    var out_rows = targets
    var names_words = List[Int32](length=out_rows * n_genes, fill=Int32(0))
    var score_words = List[Float32](length=out_rows * n_genes, fill=Float32(0))
    rank_rows_sorted(Int(coef.unsafe_ptr()), out_rows, d, rankby_abs, n_genes, Int(names_words.unsafe_ptr()),
               Int(score_words.unsafe_ptr()))
    _ = len(coef)
    var groups_out = Python.list()
    for i in range(out_rows):  # small-loop(rows: the group label of each result row)
        _ = groups_out.append(tested[i])
    var result = Python.dict()
    py_setitem(result, "groups", groups_out)
    mods.released()  # the fit may have released the GIL: re-check on this request
    var arr = mods.module("array")
    var flat_names = _py_array(arr, "i", names_words.unsafe_ptr().bitcast[UInt8](), out_rows * n_genes * 4)
    py_setitem(result, "names", _xc_array(flat_names, Python.tuple(out_rows, n_genes), "<i4", "i", context))
    var flat_scores = _py_array(arr, "f", score_words.unsafe_ptr().bitcast[UInt8](), out_rows * n_genes * 4)
    py_setitem(result, "scores", _xc_array(flat_scores, Python.tuple(out_rows, n_genes), "<f4", "f", context))
    _ = len(names_words)
    _ = len(score_words)
    _ = labels^
    return result
