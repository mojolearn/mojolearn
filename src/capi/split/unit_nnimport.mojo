# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEURAL IMPORT STACK UNIT of the split C library (lane w981, 2026-12-28: cut out of the nnrt unit, whose host
compile took 407 s; capi/split/unit_nnrt.mojo CUT AGAIN ON 2026-12-28; core/split_unit.mojo): model import and its
verification: the nn2b2 import table (autograd/import_entry_nn2b2.mojo), the HF catalog verification table
(autograd/hf_catalog_verify.mojo) and the model_verify table (autograd/model_verify_entry.mojo), reached by the units
whose function rows name them (nnsession, lmcausal, evidence) through their COARSE call only (core/seam_ids_nnrt.mojo
THE RULE): the entry, once per function plan. It serves no member family and no function table of its own
(tools/ops/capi_units.json "nnimport"). Exports `mjunit_nnimport_v1` only.

WHY A UNIT. The three tables read, lower and verify a model file; the session unit's entries run a session's member
operations. An edit of an importer or of the catalog rebuilds this library and not the session's member; the autograd
files both read stay in both. The session functions the importers call (a session opened for the imported program) are
compiled here for these callers as they were in the one root.

WHAT A CALL PAYS. Nothing new: a function plan asks for its entry once per function per process, as it asked the nnrt
unit; every later call goes through the plan's EntryRef.

This root imports the stack's modules DIRECTLY (never the seam modules autograd/seam_nnrt_*.mojo). State (Care, a
second binary): none of its own. These entries were compiled into the nnrt unit and are compiled into this one
instead; the session store they mint into and the device contexts are the named shared slots every image reads
(core/split_unit.mojo ONE PROCESS-WIDE STATE), so a session an import makes here is the session the nnrt unit's member
entry then serves, as a session made by one image was already read by the others."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_unit_fail, split_not_here, split_code_of,
)
from core.split_unit_names import SPLIT_UNIT_NNIMPORT
from core.seam_ids_nnrt import (
    SEAM_NNRT_ENTRY, NNRT_ENTRY_NN2B2_IMPORT, NNRT_ENTRY_HF_CATALOG, NNRT_ENTRY_MODEL_VERIFY,
)
from autograd.model_verify_entry import model_verify_fn_entry_v1
from autograd.import_entry_nn2b2 import nn2b2_import_entry_v1
from autograd.hf_catalog_verify import hf_catalog_verify_v1


def _entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (core/seam_ids_nnrt.mojo NNRT_ENTRY_*) of this unit: the same names
    autograd/seam_nnrt_entries.mojo's single form returns. The same table on both columns (each chooses its column
    inside)."""
    if which == NNRT_ENTRY_NN2B2_IMPORT:
        return nn2b2_import_entry_v1
    if which == NNRT_ENTRY_HF_CATALOG:
        return hf_catalog_verify_v1
    if which == NNRT_ENTRY_MODEL_VERIFY:
        return model_verify_fn_entry_v1
    raise split_not_here("nnimport", "entry " + String(which))


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_NNRT_ENTRY:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
            _entry(split_int(pp, np, 1)))
    else:
        raise split_not_here("nnimport", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NNIMPORT, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "nnimport")
        raise split_not_here("nnimport", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_nnimport_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
