# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH CALLER'S DEVICE ARRAY THIS LIBRARY TAKES (lane w701a): the one rule, and its refusal words, of a Program's run on
device arrays (autograd/session_op_admit.mojo `device_input`, whose words these are, moved here unchanged), of a
function's array written in place on the device (core/function_call.mojo `_device_views`: a "device_write" array) and of
an optimizer's parameters and gradients, over arrays and over a model (training/optim_member.mojo `_device_block`, lane
w701b; `_live_device_address`, lane w703b). A leaf over the library's column word (core/member_route_rule.mojo), so none
imports another's layer.
CARE: two compares per device array per call, and its extents once; the texts are built on the refusal only. A caller
that runs once a training step tests `device_array_served` first and names the array for the refusals after it."""
from core.device_route import DEVICE_ARRAY_WORDS, VENDOR_CUDA, VENDOR_HIP, VENDOR_METAL
from core.device_write import DEVICE_ARRAY_BIT
from core.member_dtypes import member_dtype_bytes, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_families import (
    MEMBER_FAMILY_CONFORMAL, MEMBER_FAMILY_EXPLAIN, MEMBER_FAMILY_NLME, MEMBER_FAMILY_NN_SEQUENTIAL, MEMBER_FAMILY_SEQUENCE,
)
from core.member_families import (  # `member_fit_labels_there`
    MEMBER_FAMILY_DENSITY, MEMBER_FAMILY_GRAPH, MEMBER_FAMILY_HDBSCAN, MEMBER_FAMILY_HIERARCHY,
    MEMBER_FAMILY_ISOLATION_FOREST, MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_MIXTURE, MEMBER_FAMILY_SPECTRAL,
    MEMBER_FAMILY_XCLUSTER, MEMBER_FAMILY_XNEIGHBORS,
)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR


def _device_vendor_text(vendor: Int) -> String:
    """A device array's vendor word in a refusal (core/device_route.mojo VENDOR_*)."""
    if vendor == VENDOR_CUDA:
        return String("a CUDA")
    if vendor == VENDOR_HIP:
        return String("a ROCm")
    if vendor == VENDOR_METAL:
        return String("a Metal")
    return String("an unknown (") + String(vendor) + String(")")


#: core/admission_array.mojo ADMIT_STRIDED_READ_ONLY in a device record's word 5 (core/dlpack_in.mojo), restated: a leaf
comptime _READ_ONLY = 16

#: lane w880: in an array's dtype word beside the device bit, THE LIBRARY'S OWN LEND: a Session's function node hands a
#: function its tensor where it lies (autograd/function_lend.mojo), the record core/dlpack_in.mojo makes for a caller's
#: tensor written by the session itself, on the context every session runs on (core/session_context.mojo). It never
#: comes from a caller (whose device array is a DLPack tensor), so it needs no vendor test, and it is the one device
#: array a Metal library's function reads: DLPack hands out no Metal address
comptime DEVICE_ARRAY_OWN = 1 << 40


@always_inline
def member_array_lent_method(family: Int, query: Int) -> Bool:
    """Whether an estimator's method reads arrays of its block that a SESSION lends it where they lie (DEVICE_ARRAY_OWN; lane
    w1143): the conformal wrappers' fit (query 1), conformalize and fit_conformalize (2), and (lane w1184) predict_interval
    or predict_set (3) and predict (4), which refuse any other device array themselves (conformal/conformal_member.mojo
    `_array`); and (lane w1184) the explainers' shap_values (1) and shap_interaction_values (2), as they do
    (xtrees/explain_member.mojo `_lent_at`). Two compares for any other family."""
    return (family == MEMBER_FAMILY_CONFORMAL and query >= 1 and query <= 4) or (
        family == MEMBER_FAMILY_EXPLAIN and (query == 1 or query == 2))


def member_keyword_lent(family: Int, key: String) -> Bool:
    """Whether the keyword `key` of an estimator's method takes an array that a SESSION lends it where it lies, beside an X the
    state reads there too (lane w1183; core/member_keyword_slot.mojo): THE LIST, one row a family, which the session asks
    before it lends one and the C entry before it makes a slot of it. A row enters it only with its member's reading
    (core/member_lent.mojo THE SLOT FORM). The recurrent networks: the initial states and the lengths of a fit, a step, a
    prediction, hidden_sequence and step, and a score's lengths. A Sequential: the ctc loss's target_lengths, a fit's. Lane
    w1198: the arrays of validation_data, a fit's of both; a Sequential's lengths, of a fit and a prediction; a nonlinear
    mixed-effects fit's record items. Three compares for any other family."""
    if family == MEMBER_FAMILY_NLME:
        return (key == "AMT" or key == "EVID" or key == "MDV" or key == "RATE" or key == "CMT" or key == "SS" or key == "II"
                or key == "ADDL" or key == "COV")
    if family == MEMBER_FAMILY_NN_SEQUENTIAL and key == "lengths":
        return True
    if (family == MEMBER_FAMILY_SEQUENCE or family == MEMBER_FAMILY_NN_SEQUENTIAL) and key == "validation_data":
        return True
    if family == MEMBER_FAMILY_SEQUENCE:
        return key == "lengths" or key == "h_0" or key == "c_0"
    return family == MEMBER_FAMILY_NN_SEQUENTIAL and key == "target_lengths"


@always_inline
def member_keyword_family(family: Int) -> Bool:
    """Whether a family has a row in `member_keyword_lent`: what a call given arrays asks before it reads their names."""
    return family == MEMBER_FAMILY_SEQUENCE or family == MEMBER_FAMILY_NN_SEQUENTIAL or family == MEMBER_FAMILY_NLME


def member_keyword_dtypes(key: String) -> Int:
    """The element types (a bit each, 1 << MEMBER_*) in which `member_keyword_lent`'s keyword `key` is lent: float32 and
    float64, and int32 where the elements are whole numbers. validation_data: float32 and int32 alone (a float64 label
    rounded to float32 could match another class than the host's coding finds)."""
    if key == "validation_data":
        return (1 << MEMBER_F32) | (1 << MEMBER_I32)
    return (1 << MEMBER_F32) | (1 << MEMBER_F64) | (0 if key == "h_0" or key == "c_0" else 1 << MEMBER_I32)


def member_fit_labels_there(family: Int, dtype: Int) -> Bool:
    """Whether the FIT of a kind of `family` that writes a fit_predict's int32 labels in a slot (MEMBER_DEVICE_DST_CODES) is one
    a caller may hand such a slot: THE LIST, asked by a Pipeline that ends in such a kind (ensemble/ensemble_member.mojo
    `_pipe_slot_bits`); a session's fit_predict reads the kind's own words, MEMBER_READS_FIT_LABELS and
    MEMBER_READS_FIT_MARKS (core/abi/abi_reads.mojo; tools/tests/test_abi_split_apply.py holds both equal). `dtype`:
    the public labels'; int64 ones are an outlier detector's -1 and 1, which its fit leaves as int32. A few compares."""
    if dtype == MEMBER_I64:
        return family == MEMBER_FAMILY_XNEIGHBORS  # (LocalOutlierFactor, OneClassSVM)
    return dtype == MEMBER_I32 and (
        family == MEMBER_FAMILY_DENSITY or family == MEMBER_FAMILY_HDBSCAN or family == MEMBER_FAMILY_HIERARCHY
        or family == MEMBER_FAMILY_SPECTRAL or family == MEMBER_FAMILY_GRAPH or family == MEMBER_FAMILY_XCLUSTER
        or family == MEMBER_FAMILY_KMEANS or family == MEMBER_FAMILY_MIXTURE
        or family == MEMBER_FAMILY_ISOLATION_FOREST)


#: where a device record holds its extents and its byte strides (core/device_route.mojo DEVICE_ARRAY_WORDS)
comptime DEVICE_LEND_EXTENTS = 6
comptime _DEVICE_LEND_STRIDES = 14


def device_lend_word(dtype: Int) -> Int:
    """The dtype word of an array of MEMBER dtype `dtype` this library lends where it lies (DEVICE_ARRAY_OWN)."""
    return dtype | DEVICE_ARRAY_BIT | DEVICE_ARRAY_OWN


#: lane w1132: in a device record's word 5 beside `_READ_ONLY`, of the library's own lend alone: the lender keeps the answer
#: of the call that reads this array on the device (a Session's estimator node)
comptime DEVICE_LEND_KEEPS = 32


def device_lend_record(address: Int, dtype: Int, dims: List[Int], keeps: Bool = False) -> List[Int64]:
    """The device record of the C-order array of `dims` at device `address` (this library's device 0): what a session lends a
    function or an estimator (autograd/function_lend.mojo) and a function's entry the class it fits
    (core/estimator_form.mojo `FormX`). Once per lent array."""
    var words = List[Int64](length=DEVICE_ARRAY_WORDS, fill=Int64(0))
    words[0] = Int64(address)
    words[1] = Int64(dtype)
    words[2] = Int64(len(dims))
    words[3] = Int64(MEMBER_ROUTE_VENDOR)
    if keeps:
        words[5] = Int64(DEVICE_LEND_KEEPS)
    var step = member_dtype_bytes(dtype)
    for back in range(len(dims)):  # small-loop(one array's axes, last first: at most 8)
        var axis = len(dims) - 1 - back
        words[DEVICE_LEND_EXTENTS + axis] = Int64(dims[axis])
        words[_DEVICE_LEND_STRIDES + axis] = Int64(step)
        step *= dims[axis]
    return words^


def _c_order(words: MutPointer[Int64, MutUntrackedOrigin], item: Int) -> Bool:
    """The record at `words` describes an array in C order (an empty one has no layout): its axes once."""
    var rank = Int(words[unsafe_offset=2])
    for axis in range(rank):  # small-loop(the tensor's axes: at most 8)
        if Int(words[unsafe_offset=6 + axis]) == 0:
            return True
    var step = item
    for axis in range(rank - 1, -1, -1):  # small-loop(the tensor's axes: at most 8)
        if Int(words[unsafe_offset=6 + axis]) > 1 and Int(words[unsafe_offset=14 + axis]) != step:
            return False
        step *= Int(words[unsafe_offset=6 + axis])
    return True


def device_array_served(record: Int, item: Int, written: Bool) -> Bool:
    """Whether the caller's device array of `record` passes `device_array_check` and `device_array_layout` (with
    `written`, `device_array_written`), and holds an address: the same tests with no text built (lane w703b: an
    optimizer's step asks this once per tensor; it built each tensor's name for the refusals on every step)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST or MEMBER_ROUTE_VENDOR == VENDOR_METAL:
        return False
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=record)
    if Int(words[unsafe_offset=3]) != MEMBER_ROUTE_VENDOR or Int(words[unsafe_offset=4]) != 0:
        return False
    if written and (Int(words[unsafe_offset=5]) & _READ_ONLY) != 0:
        return False
    return Int(words[unsafe_offset=0]) != 0 and _c_order(words, item)


def device_array_layout(what: String, record: Int, item: Int) raises:
    """A caller's device array (its record, core/dlpack_in.mojo's 22 words at `record`: extents at 6 .., byte strides at
    14 .., `item` its element's bytes) lies in C order, the one layout a function or an optimizer reads and writes where
    it lies; any other refused in words naming `what`. Once per device array per call, over its axes."""
    if not _c_order(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=record), item):
        raise Error("ValueError: " + what + " on a device is read and written where it lies, so it must be C-contiguous "
            + "(PyTorch: give its .contiguous() tensor, and copy a written one back)")


def device_array_written(what: String, record: Int, item: Int) raises:
    """`device_array_layout`, and the array may be written: one its producer marked read-only is refused in words."""
    if (Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=record)[unsafe_offset=5]) & _READ_ONLY) != 0:
        raise Error("ValueError: " + what + " is written in place and is a DLPack tensor its producer marked "
            + "read-only: give a writable array")
    device_array_layout(what, record, item)


def device_array_check(what: String, vendor: Int, ordinal: Int) raises:
    """A caller's device array (a CUDA / ROCm DLPack tensor as core/dlpack_in.mojo describes it) is one THIS library can
    read and write: its vendor, on device 0 (the library runs on its first visible device); any other refused in words
    naming the argument `what`."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("TypeError: " + what + ": a device array cannot be read by this library, the CPU library "
                    + "(it reads host arrays only); copy it to the host first (a PyTorch tensor: .cpu())")
    if vendor == VENDOR_METAL:
        raise Error("TypeError: " + what + ": a Metal device array cannot be lent to the library (neither "
                    + "PyTorch's MPS tensors nor MAX expose a buffer the library can read); copy it to the host "
                    + "first (.cpu())")
    if vendor != MEMBER_ROUTE_VENDOR or ordinal != 0:
        raise Error("TypeError: " + what + ": a device array on " + _device_vendor_text(vendor) + " device "
                    + String(ordinal) + " cannot be read by this library, which runs on " + _device_vendor_text(
                        MEMBER_ROUTE_VENDOR) + " device 0; move it there (.to('cuda:0')) or to the host (.cpu())")
