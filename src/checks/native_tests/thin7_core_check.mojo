# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE THIN7-CORE NATIVE CHECK (lane thin7-core, 2026-12-09): the decisions the seventh adapter pass moved out of every
hand-written runtime into the core, checked on the host column through the core bodies the C library calls:

  LIST ITEM SHAPE (core/member_schema_run.mojo `schema_attribute_item_rank`; was python_capi `_read_item`'s "one row
  is a vector" and Lean's `rows <= 1 ? 1 : 2`): None -1, one integer 0, a single-row item 1, any other 2.
  BOOL ATTRIBUTES (`schema_attribute_copy` with dst MOJOLEARN_DTYPE_BOOL; was python_capi's astype(bool) and MATLAB's
  as_dtypes -2): one-byte flags written as booleans (v != 0), row-major and column-major.
  THE SCHEMA WORDS the mechanisms read: a CNN method's x form METHOD_X_IMAGES (the rank-4 X laid out by the core),
  IncrementalPCA.components_ / KernelPCA.eigenvectors_ assignable, RadiusNeighbors*'s effective_metric_params_ a
  MAPPING container typed by its param p, CNNClassifier.weights' items shaped by weight_shapes_.
  THE MAPPING'S TYPE RULE (core/member_container_result.mojo `container_param_is_int`): an item follows the int-ness of
  its parameter's given value, else of its default.
  THE MAPPING ANSWER (lane core-audit): one key as an int / float item, a read of no values the empty mapping, more
  values than keys refused.

Cost: no fit, no device: words read from the schema table and small buffers in memory. The tests are independent
units, run by TestSuite (each its own case).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_dtypes import MEMBER_U8, MEMBER_BOOL, MEMBER_I64, MEMBER_F64
from core.member_schema import SchemaAt, schema_check_param, schema_find
from core.member_schema_text import schema_param_index
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import (
    SchemaAttributeRead, schema_attribute_item_rank, schema_attribute_copy, schema_attribute_find, schema_method_find,
)
from core.member_schema_types import (
    METHOD_X_IMAGES, SCHEMA_CONTAINER_MAPPING, SCHEMA_ATTR_BLOCK, SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT,
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_TEXT,
)
from core.member_schema_state import MemberSchemaRecord
from core.member_container_result import container_param_is_int
from core.member_container_result import _mapping  # lane core-audit: the mapping answer itself
from core.function_call import _field_at
from core.result_store import RESULT_LAYOUT_COLUMN_MAJOR, ResultArray


def test_item_rank() raises:
    var single = SchemaAttributeRead(1, 4, MEMBER_F64, 0, 4)
    require(schema_attribute_item_rank(single) == 1, "a single-row item is rank 1")
    var matrix = SchemaAttributeRead(3, 4, MEMBER_F64, 0, 4)
    require(schema_attribute_item_rank(matrix) == 2, "a 3 x 4 item is rank 2")
    var empty = SchemaAttributeRead(0, 4, MEMBER_F64, 0, 4)
    require(schema_attribute_item_rank(empty) == 2, "a 0 x 4 item keeps its two axes (Python's rule)")
    var held = SchemaAttributeRead(7)
    require(schema_attribute_item_rank(held) == 0, "one held integer is rank 0")
    var none = SchemaAttributeRead(0, 0, MEMBER_F64, 0, 0)
    none.none = True
    require(schema_attribute_item_rank(none) == -1, "a None item is -1")


def test_bool_attribute_copy() raises:
    var words = List[UInt8](length=4, fill=UInt8(0))
    words[1] = UInt8(3)  # a nonzero flag that is not 1: written True (1)
    words[2] = UInt8(0)
    var read = SchemaAttributeRead(2, 2, MEMBER_U8, Int(words.unsafe_ptr()), 2)
    var dst = List[UInt8](length=4, fill=UInt8(9))
    schema_attribute_copy(read, Int(dst.unsafe_ptr()), 4, MEMBER_BOOL)
    require(dst[0] == 0 and dst[1] == 1 and dst[2] == 0 and dst[3] == 0, "row-major booleans [0, 1, 0, 0]")
    var col = List[UInt8](length=4, fill=UInt8(9))
    schema_attribute_copy(read, Int(col.unsafe_ptr()), 4, MEMBER_BOOL | RESULT_LAYOUT_COLUMN_MAJOR)
    require(col[0] == 0 and col[1] == 0 and col[2] == 1 and col[3] == 0, "column-major booleans [0, 0, 1, 0]")
    _ = len(words)  # read through the view's address above


def test_schema_words() raises:
    ref cnn = schema_estimator_ref(schema_find("CNNClassifier"))[]
    var fit = schema_method_find(cnn, "fit")
    require(fit >= 0 and cnn.methods[fit].x_vector == METHOD_X_IMAGES, "CNNClassifier.fit takes images (x form 5)")
    var weights = schema_attribute_find(cnn, "weights")
    var shapes = schema_attribute_find(cnn, "weight_shapes_")
    require(weights >= 0 and cnn.attributes[weights].item_shapes_at == shapes,
            "CNNClassifier.weights' items are shaped by weight_shapes_")
    ref ipca = schema_estimator_ref(schema_find("IncrementalPCA"))[]
    var comps = schema_attribute_find(ipca, "components_")
    require(comps >= 0 and ipca.attributes[comps].assignable and ipca.attributes[comps].source == SCHEMA_ATTR_BLOCK,
            "IncrementalPCA.components_ is an assignable whole block")
    var mean = schema_attribute_find(ipca, "mean_")
    require(mean < 0 or not ipca.attributes[mean].assignable, "IncrementalPCA.mean_ is not assignable")
    ref kpca = schema_estimator_ref(schema_find("KernelPCA"))[]
    var eig = schema_attribute_find(kpca, "eigenvectors_")
    require(eig >= 0 and kpca.attributes[eig].assignable, "KernelPCA.eigenvectors_ is assignable")
    ref rnr = schema_estimator_ref(schema_find("RadiusNeighborsRegressor"))[]
    var emp = schema_attribute_find(rnr, "effective_metric_params_")
    require(emp >= 0 and rnr.attributes[emp].container == SCHEMA_CONTAINER_MAPPING,
            "effective_metric_params_ is a mapping")
    # lane w709: metric_params' w, V and VI beside p
    require(len(rnr.attributes[emp].item_keys) == 4 and rnr.attributes[emp].item_keys[0] == "p"
            and rnr.attributes[emp].item_keys[3] == "VI"
            and len(rnr.attributes[emp].item_types_of) >= 1 and rnr.attributes[emp].item_types_of[0] == "p",
            "its key p follows the param p")


def test_mapping_type_rule() raises:
    var index = schema_find("RadiusNeighborsRegressor")
    ref e = schema_estimator_ref(index)[]
    var record = MemberSchemaRecord()
    record.keys.append(String("p"))
    record.values.append(SchemaValue(SCHEMA_VALUE_INT, 3.0, Int64(3), String("")))
    require(container_param_is_int(record, e, String("p")), "p given as an int: an int item")
    var as_float = MemberSchemaRecord()
    as_float.keys.append(String("p"))
    as_float.values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 1.5, String("")))
    require(not container_param_is_int(as_float, e, String("p")), "p given as a float: a float item")
    var unset = MemberSchemaRecord()
    var p = -1
    for j in range(len(e.params)):  # small-loop(the estimator's params)
        if e.params[j].name == "p":
            p = j
    require(p >= 0, "RadiusNeighborsRegressor has a param p")
    require(container_param_is_int(unset, e, String("p")) == (e.params[p].default_value.kind == SCHEMA_VALUE_INT),
            "p not given: the default's int-ness")


def test_mapping_answer() raises:
    """Lane core-audit: the "mapping" container itself (`_mapping`, reached by member_container_result for
    effective_metric_params_): one value under key "p" as an int item when p is an int (int64: the read is float64),
    a float item when p is a float; a read of NO values is the empty mapping (no item field, the read's class only);
    more values than keys refused in words, never cut."""
    var index = schema_find("RadiusNeighborsRegressor")
    ref e = schema_estimator_ref(index)[]
    var which = schema_attribute_find(e, "effective_metric_params_")
    require(which >= 0, "RadiusNeighborsRegressor has effective_metric_params_")
    var value = List[Float64](length=5, fill=2.0)
    var one = SchemaAttributeRead(1, 1, MEMBER_F64, Int(value.unsafe_ptr()), 1)
    var as_int = MemberSchemaRecord()
    as_int.keys.append(String("p"))
    as_int.values.append(SchemaValue(SCHEMA_VALUE_INT, 2.0, Int64(2), String("")))
    var got = _mapping(as_int, e, which, one)
    var p = _field_at(got, String("p"))
    require(p >= 0 and got[p].rank == 0 and got[p].dtype == MEMBER_I64
            and MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(got[p].data.unsafe_ptr()))[] == 2,
            "p given as an int: the item p is the int64 2")
    _ = got^  # (lane cxc-checks, 2026-12-11) the read above dereferences got's data after its last named use
    var as_float = MemberSchemaRecord()
    as_float.keys.append(String("p"))
    as_float.values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 2.0, String("")))
    var got_f = _mapping(as_float, e, which, one)
    var pf = _field_at(got_f, String("p"))
    require(pf >= 0 and got_f[pf].dtype == MEMBER_F64, "p given as a float: the item p is a float64")
    var empty = SchemaAttributeRead(0, 1, MEMBER_F64, Int(value.unsafe_ptr()), 1)
    var got_e = _mapping(as_int, e, which, empty)
    require(_field_at(got_e, String("p")) < 0 and _field_at(got_e, String("@read_dtype")) >= 0,
            "a read of no values is not the empty mapping")
    # five 2.0 for four keys are no packed mapping either (a 2 x 2 matrix of one value)
    var five = SchemaAttributeRead(1, 5, MEMBER_F64, Int(value.unsafe_ptr()), 5)
    var said = String("")
    try:
        _ = _mapping(as_int, e, which, five)
    except error:
        said = String(error)
    require(said.find("holds 5 values for 4 keys") >= 0, "five values for four keys were not refused: " + said)
    _ = len(value)  # read through the reads' address above
    # lane w709: the packed mapping {'p': 3.0, 'w': [4.0, 0.25]}
    var packed: List[Float64] = [0.0, 0.0, 1.0, 0.0, 3.0, 1.0, 1.0, 2.0, 0.0, 4.0, 0.25]
    var both = SchemaAttributeRead(1, 11, MEMBER_F64, Int(packed.unsafe_ptr()), 11)
    var got_p = _mapping(as_int, e, which, both)
    var pp = _field_at(got_p, String("p"))
    var pw = _field_at(got_p, String("w"))
    require(pp >= 0 and got_p[pp].rank == 0 and got_p[pp].dtype == MEMBER_F64 and pw >= 0 and got_p[pw].rank == 1
            and got_p[pw].rows == 2, "the packed mapping's p and w")
    require(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(got_p[pp].data.unsafe_ptr()))[] == 3.0
            and MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(got_p[pw].data.unsafe_ptr()))[1] == 0.25,
            "the packed mapping's values")
    _ = got_p^
    _ = len(packed)  # read through the read's address above


def test_bisecting_kmeans_init_takes_no_array() raises:
    """An array of centers (which scikit-learn's KMeans takes and its BisectingKMeans refuses) and a tuple of numbers are
    refused in the parameter's own words, never as a value the C path does not serve; the two names pass."""
    ref e = schema_estimator_ref(schema_find("BisectingKMeans"))[]
    var at = schema_param_index(e, "init")
    require(at >= 0, "BisectingKMeans has no init")
    var keys: List[String] = [String("init")]
    for form in range(2):  # small-loop(the two container forms)
        var centers: List[Float64] = [0.0, 4.0]
        var given = List[SchemaValue]()
        if form == 0:
            given.append(SchemaValue(SCHEMA_VALUE_ARRAY, centers^, 1, List[String]()))
        else:
            given.append(SchemaValue(centers^))
        var said = String("")
        try:
            schema_check_param(e, keys, given, at, True, SchemaAt())
        except refusal:
            said = String(refusal)
        require(said.find("The 'init' parameter of BisectingKMeans must be a str among {'k-means++', 'random'}") >= 0,
                "init given as a container was not refused in its own words: " + said)
    var name = List[SchemaValue]()
    name.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("k-means++")))
    schema_check_param(e, keys, name, at, True, SchemaAt())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
