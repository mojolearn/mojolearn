# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of two core reads lane parity-large-c restored (lane coverage, 2026-12-08), each the driver of one
fault arm in tools/identity_lanes/native_faults.checks (block coverage-c2):

  - Conv2d's normalized config attributes (x_cnn/nn_cnn_layer_member.mojo `_config_pair`, the by-name blocks
    FAMILY+41 .. +44 behind kernel_size, stride, dilation, padding): a Conv2d made with distinct pairs answers each
    pair in its own place (arm x_cnn/sabotage/c_config_stride_slot.patch reads stride from kernel_size's words);
  - AdditiveChi2Sampler's sparse transform CSR fill (neighbors/chi2_run.mojo `achi2_csr_run`, the body the member's
    sparse-X branch runs, core/xneighbors_member.mojo `_ac_transform`): a 2 x 3 map's three nonzeros (arm
    neighbors/sabotage/c_achi2_csr_rows.patch fills one row fewer).

Light fixtures (a few values); two independent one-call tests: nothing to split.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS
from x_cnn.nn_cnn_admit import nn_cnn_construct_words, NN_CNN_CONV2D
from x_cnn.nn_cnn_layer_member import NnCnnSlot, nn_cnn_slot_new, _config_pair
from neighbors.chi2_run import achi2_csr_run

comptime _SlotP = MutPointer[NnCnnSlot, MutUntrackedOrigin]


def _int(v: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(v), String(""))


def _pair(a: Int, b: Int) -> SchemaValue:
    var v = SchemaValue(SCHEMA_VALUE_NUMBERS, 0.0, String(""))
    v.numbers.append(Float64(a))
    v.numbers.append(Float64(b))
    return v^


def _pair_at(p: _SlotP, which: Int) raises -> Tuple[Float64, Float64]:
    var view = _config_pair(p, which)
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=view.data)
    return (words[0], words[1])


def test_conv2d_config_pairs() raises:
    # Conv2d(2, 3, kernel_size=(3, 2), stride=(2, 1), padding=(1, 0), dilation=(1, 2)), as checks/native_tests/
    # nn_cnn_member_check.mojo `_conv` makes one
    var finals = List[SchemaValue]()
    finals.append(_int(2))
    finals.append(_int(3))
    finals.append(_pair(3, 2))
    finals.append(_pair(2, 1))
    finals.append(_pair(1, 0))
    finals.append(_pair(1, 2))
    finals.append(_int(1))
    finals.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String("")))
    finals.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("zeros")))
    finals.append(_int(0))
    finals.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
    var slot = nn_cnn_slot_new(nn_cnn_construct_words(NN_CNN_CONV2D, finals, 0))
    var p = _SlotP(unsafe_from_address=Int(UnsafePointer(to=slot)))
    var kernel = _pair_at(p, 0)
    require(kernel[0] == 3.0 and kernel[1] == 2.0, "kernel_size (3, 2)")
    var stride = _pair_at(p, 1)
    require(stride[0] == 2.0 and stride[1] == 1.0, "stride (2, 1)")
    var dilation = _pair_at(p, 2)
    require(dilation[0] == 1.0 and dilation[1] == 2.0, "dilation (1, 2)")
    var padding = _pair_at(p, 3)
    require(padding[0] == 1.0 and padding[1] == 0.0, "padding (1, 0) as (top, left)")
    _ = slot^


def test_achi2_sparse_csr_fill() raises:
    # the 2 x 3 map [[0, 1, 0], [2, 0, 3]]: indptr [0, 1, 3], indices [1, 0, 2], data [1, 2, 3]
    var dense: List[Float32] = [0.0, 1.0, 0.0, 2.0, 0.0, 3.0]
    var data = List[Float32](length=3, fill=0.0)
    var indices = List[Int32](length=3, fill=Int32(-1))
    var indptr = List[Int32](length=3, fill=Int32(-1))
    achi2_csr_run(Int(dense.unsafe_ptr()), 2, 3, Int(data.unsafe_ptr()), Int(indices.unsafe_ptr()),
                  Int(indptr.unsafe_ptr()))
    require(indptr[0] == 0 and indptr[1] == 1 and indptr[2] == 3, "achi2 sparse transform indptr")
    require(indices[0] == 1 and indices[1] == 0 and indices[2] == 2, "achi2 sparse transform indices")
    require(data[0] == 1.0 and data[1] == 2.0 and data[2] == 3.0, "achi2 sparse transform data")
    _ = dense
    _ = data
    _ = indices
    _ = indptr


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
