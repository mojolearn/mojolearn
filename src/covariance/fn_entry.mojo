# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The covariance functions' entry "mojolearn.covariance.v1" (lane new-finance, 2026-12-06): one Python-free
`NativeDescriptorCall` per column for scikit-learn's `empirical_covariance`, `shrunk_covariance`, `ledoit_wolf`,
`ledoit_wolf_shrinkage`, `oas` and `log_likelihood` (core/schema/functions/covariance.json describes each public
function over the operations below; covariance/words.mojo holds the request layout).

`covariance_fn_v1[DEVICE]` runs covariance/run.mojo's programs on the x_prep transport of its column, named at
compile time as the Covariance members' route names it (core/member_route_rows_new_finance.mojo): DEVICE False the
host transport (the CPU column), True the device transport (a GPU column). The function route row
(covariance/function_rows_covariance.mojo) names the instance of its column; a host build never elaborates the device
one. The same programs as the estimators' fits, so `ledoit_wolf(X)` and `LedoitWolf().fit(X)` give the same words.

The entry runs the value refusals the schema cannot state (the kind word, the batch) itself; the schema checks the
shapes, dtypes, finiteness and the parameters' ranges in scikit-learn's words before the call.
"""
from std.memory import unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from x_prep.prep_classify_prog_run import ClsRunPlan, ClsBorrowed
from naive_bayes.nb_route_rows import (  # lane untangle3: the kernel leaf (O7), not the NaiveBayes member
    naive_bayes_route_image_flags, NB_ROUTE_OUT, NB_ROUTE_SCRATCH, NB_ROUTE_RANGES, NB_ROUTE_DEV_STORE,
    NB_ROUTE_TAKE_ROWS,
)
# the x_prep transport through the prep stack's entry (x_prep/seam_prep.mojo: the entry itself in the single library,
# the prep unit's in a split build; once per function call, kept in the run plan)
from x_prep.seam_prep import seam_xp_transport_host, seam_xp_transport_device
from core.device_lent import LentAnswers, LentSlots, device_answer_end
from core.device_write import on_device
from core.member_dtypes import MEMBER_F32
from core.result_store import ResultArray, result_mint
from core.session_context import sequence_ctx
from core.transport_abi import XP_OP_COUNT
from covariance.words import (
    COVARIANCE_FN_ABI, COV_FN_FIT, COV_FN_SHRUNK, COV_FN_LOGLIK, COVARIANCE_FN_OPERATION_COUNT, COVARIANCE_FN_ADDRESSES,
    COVARIANCE_FN_INTS, COVARIANCE_FN_FLOATS, COV_KINDS, COV_KIND_EMPIRICAL, COV_KIND_SHRUNK,
)
from covariance.run import cov_fit_run, cov_shrunk_run, cov_loglik_run

comptime _I = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
#: the function id of a RESULT an entry mints (metrics/metrics_fn_out.mojo FN_ENTRY_MINTED: nothing reads it)
comptime _ENTRY_MINTED = -1


def cov_fn_plan[DEVICE: Bool]() raises -> ClsRunPlan:
    """The run plan of this column's x_prep transport (core/naive_bayes_member.mojo `_run_plan` over the route the
    member's row builds). Raises only in a split build, when the prep unit cannot be loaded."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var flags = naive_bayes_route_image_flags[DEVICE]()
    var entry: EntryRef
    comptime if DEVICE:
        entry = EntryRef(seam_xp_transport_device(), entry_ref_word(m, v, XP_OP_COUNT))
    else:
        entry = EntryRef(seam_xp_transport_host(), entry_ref_word(m, v, XP_OP_COUNT))
    var dev_store = (flags & NB_ROUTE_DEV_STORE) != 0
    return ClsRunPlan(entry, (flags & NB_ROUTE_OUT) != 0, (flags & NB_ROUTE_SCRATCH) != 0,
                      (flags & NB_ROUTE_RANGES) != 0, dev_store, dev_store and (flags & NB_ROUTE_TAKE_ROWS) != 0)


def _operation[DEVICE: Bool](operation: Int, a: _I, p: _I, f: _F64P) raises -> Int:
    """One operation; 0, or the handle of the RESULT whose one field is the matrix a call lent an array answers on the device
    (the schema's "entry_result"; lane w928): such a call has no buffer for it, address 2 is 0."""
    var n = p[unsafe_offset=0]
    var d = p[unsafe_offset=1]
    if d < 1 or n < 1:
        raise Error("ValueError: mojolearn covariance: the arrays hold at least one row and one column")
    var plan = cov_fn_plan[DEVICE]()
    # lane w911: a matrix lent on the device is a slot of the store the programs read (x_prep/prep_classify_run.mojo
    # `cls_borrowed_run_body`, a hand-off X): copied into the arena there, never through the host. One bit test each
    var lent = LentSlots()
    var first = a[unsafe_offset=0]
    var second = a[unsafe_offset=1]
    if on_device(p[unsafe_offset=5]):
        first = lent.word(a[unsafe_offset=0], (d * d if operation == COV_FN_LOGLIK else (n * d * d if operation == COV_FN_SHRUNK
                                                                           else n * d)), True)
    if on_device(p[unsafe_offset=6]):
        second = lent.word(a[unsafe_offset=1], d * d, True)
    # the matrix the function answers, of a call lent its input and given no buffer: the field's own device words, which the
    # program's runner fills from the arena before it waits
    var answers = LentAnswers(p[unsafe_offset=7] != 0 and a[unsafe_offset=2] == 0 and on_device(p[unsafe_offset=5]))
    var slot = -1
    var address = 0
    if answers.there:
        address = answers.make(String("covariance") if p[unsafe_offset=2] == COV_KIND_EMPIRICAL and operation == COV_FN_FIT
                               else String("shrunk_cov"), MEMBER_F32, [d, d], 4 * d * d, 0)
        slot = lent.slot(address, d * d)
    if operation == COV_FN_FIT:
        var kind = p[unsafe_offset=2]
        if kind < 0 or kind >= COV_KINDS:
            raise Error("RuntimeError: mojolearn covariance entry: unknown estimator kind " + String(kind))
        if kind == COV_KIND_SHRUNK and not (f[unsafe_offset=0] >= 0.0 and f[unsafe_offset=0] <= 1.0):
            raise Error("ValueError: The 'shrinkage' parameter of shrunk_covariance must be a float in the range "
                        + "[0.0, 1.0]. Got " + String(f[unsafe_offset=0]) + " instead.")
        var kept = 0
        var fitted = cov_fit_run(plan, ClsBorrowed(first, n * d, 0, 0, 0, 0), n, d, kind, p[unsafe_offset=3] != 0, f[unsafe_offset=0], False,
                                 -1, kept, slot)
        if a[unsafe_offset=2]:
            unsafe_memcpy(dest=_F32P(unsafe_from_address=a[unsafe_offset=2]), src=fitted.covariance.unsafe_ptr(), count=d * d)
        if a[unsafe_offset=3]:
            _F64P(unsafe_from_address=a[unsafe_offset=3])[unsafe_offset=0] = fitted.shrinkage
    elif operation == COV_FN_SHRUNK:
        if not (f[unsafe_offset=0] >= 0.0 and f[unsafe_offset=0] <= 1.0):
            raise Error("ValueError: The 'shrinkage' parameter of shrunk_covariance must be a float in the range "
                        + "[0.0, 1.0]. Got " + String(f[unsafe_offset=0]) + " instead.")
        if slot >= 0 and n != 1:
            raise Error("RuntimeError: mojolearn covariance entry: one matrix is answered on the device")
        cov_shrunk_run(plan, first, n, d, f[unsafe_offset=0], a[unsafe_offset=2], slot)
    else:
        # COV_FN_LOGLIK: the two d x d matrices
        if a[unsafe_offset=1] == 0:
            raise Error("RuntimeError: mojolearn covariance entry: log_likelihood needs the precision")
        var ll = cov_loglik_run(plan, first, second, d)
        if a[unsafe_offset=3]:
            _F64P(unsafe_from_address=a[unsafe_offset=3])[unsafe_offset=0] = ll
    var word = 0
    comptime if DEVICE:
        if slot >= 0:
            device_answer_end(sequence_ctx(), address, d * d, MEMBER_F32)
            var fields = List[ResultArray]()
            answers.give_into(fields)
            word = result_mint(_ENTRY_MINTED, fields^)
    lent.keep()  # the slots the run above read and wrote
    return word


def covariance_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                   result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.covariance.v1" on the column DEVICE names (module note)."""
    try:
        if (na != COVARIANCE_FN_ADDRESSES or np != COVARIANCE_FN_INTS or nf != COVARIANCE_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: covariance entry: the request layout differs")
        if operation < 0 or operation >= COVARIANCE_FN_OPERATION_COUNT:
            raise Error("RuntimeError: covariance entry: unknown operation " + String(operation))
        _I(unsafe_from_address=result)[] = _operation[DEVICE](operation, _I(unsafe_from_address=aa),
                                                              _I(unsafe_from_address=pp), _F64P(unsafe_from_address=ff))
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
