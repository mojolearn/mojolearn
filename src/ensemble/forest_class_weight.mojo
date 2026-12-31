# SPDX-License-Identifier: Apache-2.0
"""THE FOREST CLASS WEIGHTS IN CORE (lane M-TREES, pass 3, 2026-12-06): the row weights of a tree, forest or
extra-trees classifier fit with `class_weight='balanced'`, computed by the member's own FIT from the class codes it
is handed, so the C path (and every adapter generated over it) serves `class_weight='balanced'` on
DecisionTreeClassifier, RandomForestClassifier and ExtraTreesClassifier with the bits of the Python door. No Python.

THE DOOR'S RULE, read from it (bindings/member_tree_boundary_door.mojo `_forest_member_fit` :384-404, over
bindings/trees_public_inputs_door.mojo `trees_class_weight_rows` :379, `trees_weighted_rows` :395,
`trees_class_rows_only` :415 and bindings/class_weight_rows_boundary_pack.mojo `class_weight_rows_admitted` :48):

  * the class rows: for 'balanced' the class counts of the codes (LABEL_WEIGHTS_COUNTS, the x_trees image's
    `code_counts`), widened to int64, scikit-learn's ratios n / (k * count_c) (core/array_helpers_impl.mojo
    `class_ratio_f64`, mode 0), the per-class float32 plan (core/class_weight_plan.mojo `class_weight_rows_plan`:
    its narrowing and refusals) and the row gather (LABEL_WEIGHTS_ROWS); none when every class weight is 1;
  * the RF layout (RandomForestClassifier, DecisionTreeClassifier splitter='best'): no sample weights -> the class
    rows, or an UNWEIGHTED fit when every class weight is 1; sample weights -> the sample weights times the class
    rows, one correctly rounded float32 product per row (LABEL_WEIGHTS_MULTIPLY, `x_trees_mul_f32`), or the sample
    weights alone when every class weight is 1;
  * the ET layout (ExtraTreesClassifier and the one-tree ExtraTrees fit of a DecisionTreeClassifier
    splitter='random', `forest_dt_random_inner` copies class_weight to it): ALWAYS a weighted fit
    (`trees_weighted_rows` with the sample weights or n ones): (sample weights or ones) times the class rows, or the
    sample weights (or ones) alone when every class weight is 1. A product with a one is the other factor exactly
    (one float32 product of x and 1.0 is x), so the ones are never multiplied: the class rows are handed as they
    are, the same words.

The kernels are the x_trees image's label-weights kernels through their typed descriptor (core/label_weights_native.mojo
`label_weights_native_v1`, the descriptor the door reaches through its provider and core/ensemble_member.mojo
`_tree_class_rows` calls for a nested tree): on the library's own column (the host kernels on the CPU column, the
device kernels on a GPU column), as the door's image on the same column. ONE BODY with the ensemble member: its
`_tree_class_rows` reads its class-weight tail (mode, dict table) and calls `forest_class_rows` (audit of lane
M-TREES: the copy it held, word for word, is gone).

Cost: once per FIT of a class-weighted classifier, never per tree or per row of a loop of the member: two kernel
calls over the rows (counts, gather), a k-word plan, and one product pass when sample weights are given; a fit
without the option pays one option-word compare (core/forest_member_run.mojo `_fit`). Stateless: no slot, no global
(the descriptor's process slot is not touched here); two copies in two binaries are safe.
"""
from core.array_helpers_impl import class_ratio_f64
from core.class_weight_plan import ClassWeightInputs, class_weight_rows_plan
from core.label_weights_native_api import (
    LabelWeightsDriver, LabelWeightsRequest, LABEL_WEIGHTS_COUNTS, LABEL_WEIGHTS_ROWS, LABEL_WEIGHTS_MULTIPLY,
)
from core.label_weights_native import label_weights_native_v1
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

#: The forest member's class-weight option word values (core/forest_member_run.mojo FM_OPTION_CLASS_WEIGHT): none,
#: and 'balanced' (the schemas' `class_weight` spelling code, core/schema/tree.json, forest.json, extra_trees.json).
comptime FOREST_CW_NONE = 0
comptime FOREST_CW_BALANCED = 1
#: a dict class_weight: its k weights in the fit's class order follow as option words (core/forest_member_run.mojo
#: FM_OPTION_CW_TABLE; audit of lane M-TREES)
comptime FOREST_CW_DICT = 2

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def forest_class_rows(balanced: Bool, mut inputs: ClassWeightInputs, codes: Int, n: Int, k: Int,
                      mut rows: List[Float32]) raises -> Int:
    """The float32 class_weight row weights of `n` int32 class codes at `codes` (k classes): for `balanced` the
    ratios are computed here (`inputs` is filled), else `inputs` holds the k dict weights read at UNPACK with their
    all-one flag. Answers the rows' address (the words are in `rows`), or 0 when every class weight is 1 (the
    door's `None`). The door's body (module note), step for step."""
    var driver = LabelWeightsDriver(label_weights_native_v1)
    if balanced:
        var counts = List[Int32](length=max(k, 1), fill=Int32(0))
        _ = driver.run(LABEL_WEIGHTS_COUNTS, LabelWeightsRequest(codes if n > 0 else 0, Int(counts.unsafe_ptr()), 0,
                                                                  n, k))
        var wide = List[Int64](length=max(k, 1), fill=Int64(0))
        for c in range(k):  # small-loop(k class counts widened to int64, as the door's cast)
            wide[c] = Int64(counts[c])
        inputs.values = List[Float64](length=k, fill=0.0)
        if k > 0 and class_ratio_f64(_I64P(unsafe_from_address=Int(wide.unsafe_ptr())),
                                     _F64P(unsafe_from_address=Int(inputs.values.unsafe_ptr())), k, n, 0) != 0:
            raise Error("ZeroDivisionError: division by zero")
        _ = len(counts)  # the counts kernel wrote through their address
        _ = len(wide)  # the ratios read them through their address
    var plan = class_weight_rows_plan(inputs, balanced)
    if plan.all_one:
        return 0
    rows = List[Float32](length=max(n, 1), fill=0.0)
    if n > 0:
        _ = driver.run(LABEL_WEIGHTS_ROWS, LabelWeightsRequest(codes, Int(plan.words.unsafe_ptr()),
                                                               Int(rows.unsafe_ptr()), n, k))
    _ = len(plan.words)  # the gather above read the plan's words through their address
    return Int(rows.unsafe_ptr())


def forest_weighted_rows(sample: Int, class_rows: Int, n: Int, et: Bool, mut ones: List[Float32],
                         mut product: List[Float32]) raises -> Int:
    """The fit's row weights from the sample weights at `sample` (0: none) and the class rows at `class_rows`
    (0: every class weight is 1), by the door's rule of the module note: the RF layout answers 0 (an unweighted
    fit) when both are 0; the ET layout then answers `n` ones (`ones` holds them). Both given: their float32
    product (LABEL_WEIGHTS_MULTIPLY, the door's kernel) in `product`. Answers an address the fit reads while the
    caller keeps `ones` and `product` alive."""
    if class_rows == 0:
        if sample != 0 or not et:
            return sample
        ones = List[Float32](length=max(n, 1), fill=Float32(1.0))
        return Int(ones.unsafe_ptr())
    if sample == 0:
        return class_rows
    product = List[Float32](length=max(n, 1), fill=0.0)
    if n > 0:
        var driver = LabelWeightsDriver(label_weights_native_v1)
        _ = driver.run(LABEL_WEIGHTS_MULTIPLY, LabelWeightsRequest(sample, class_rows, Int(product.unsafe_ptr()), n, 0))
    return Int(product.unsafe_ptr())


#: a LIST of dicts class_weight (lane trees-multi2, core/member_class_weight.mojo MEMBER_CW_DICT_LIST, the same value):
#: the K = sum k_o weights, output after output, follow as option words (FM_OPTION_CW_TABLE)
comptime FOREST_CW_DICT_LIST = 5
#: 'balanced_subsample' (core/schema/forest.json, extra_trees.json): with a bootstrap every tree weighs its own draws in
#: the image's fit (ensemble/tree_class_weight.mojo; no row weights are made here), without one it is 'balanced', as
#: scikit-learn's
comptime FOREST_CW_SUBSAMPLE = 6


def _output_codes(codes: Int, n: Int, n_outputs: Int, o: Int, dst: Int):
    """Output o's int32 codes out of the rows x n_outputs codes at `codes` into `dst` (n words), split over the host
    workers by rows: the label-weights kernels read one output's codes as one column (a copy of words)."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var source = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes)
    var target = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)

    def task(unit: Int) {imm source, imm target, imm chunk, imm n, imm n_outputs, imm o}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one task's rows)
            target[unsafe_offset=r] = source[unsafe_offset=r * n_outputs + o]

    host_parallelize(task, tasks)


def forest_class_rows_multi(balanced: Bool, table: ClassWeightInputs, codes: Int, n: Int, counts: List[Int],
                            mut rows: List[Float32], sample: Int = 0) raises -> Int:
    """A MULTI-OUTPUT classifier's class_weight row weights (lane trees-multi2; scikit-learn `compute_sample_weight`
    for a 2-D y): each output's class rows by the single-output body (`forest_class_rows` over that output's codes,
    'balanced' from its own counts, or its dict's k_o weights: `table` holds the K = sum k_o dict weights output
    after output), then their product over the outputs in output order, one correctly rounded float32 product per
    row and output (LABEL_WEIGHTS_MULTIPLY, the door's kernel); an output whose weights are all 1 is no factor.
    `sample` (lane w1090i; 0: none): the caller's float32 row weights, the FIRST factor, so that each output is one
    product a row on the device too (ensemble/forest_member_run.mojo `_class_rows_multi_there`, the same order).
    `codes` int32 rows x outputs. Answers the rows' address (the words in `rows`), or 0 when every output's weights
    are all 1. The outputs are a driver loop (a few per fit), each step parallel over the rows."""
    var n_out = len(counts)
    var column = List[Int32](length=max(n, 1), fill=Int32(0))
    var held = List[Float32]()
    var acc = sample
    var offset = 0
    var driver = LabelWeightsDriver(label_weights_native_v1)
    for o in range(n_out):  # driver-loop: over outputs (each output's class rows, then one product pass)
        var k = counts[o]
        _output_codes(codes, n, n_out, o, Int(column.unsafe_ptr()))
        var inputs = ClassWeightInputs()
        if not balanced:
            for c in range(k):  # small-loop(one output's dict weights)
                var value = table.values[offset + c] if offset + c < len(table.values) else 1.0
                inputs.append_validated(value, value == 1.0)
        offset += k
        var own = List[Float32]()
        var addr = forest_class_rows(balanced, inputs, Int(column.unsafe_ptr()), n, k, own)
        if addr == 0:
            continue
        if acc == 0:
            held = own^
            acc = Int(held.unsafe_ptr())
            continue
        var product = List[Float32](length=max(n, 1), fill=0.0)
        if n > 0:
            _ = driver.run(LABEL_WEIGHTS_MULTIPLY, LabelWeightsRequest(acc, addr, Int(product.unsafe_ptr()), n, 0))
        _ = len(own)  # read through its address by the product above
        # lane fix-round2b (identity.trees-multi.rf-cw-dicts, "class weights must have positive total"): `held` (the
        # running product `acc` points into) is named here, after the multiply read it. Unnamed, its value was dead
        # from the `addr == 0` test on (its next use is the assignment below), so Mojo freed it there and `product`'s
        # zero-filled allocation of the same size took its block: the multiply read zeros, every row weight was 0
        _ = len(held)
        held = product^
        acc = Int(held.unsafe_ptr())
    _ = len(column)  # read through its address by every output's class rows
    if len(held) == 0:  # (no output's class rows: the sample weights alone are no answer of this body)
        return 0
    rows = held^
    return Int(rows.unsafe_ptr())
