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
