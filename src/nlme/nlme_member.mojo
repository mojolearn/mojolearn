# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NLME FAMILY (50) AS A MEMBER (lane N-NLME, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1, 7.1 row
N-NLME): `NonlinearMixedEffects` (bindings/mojolearn/_pmx_estimator.py) as a state of the C library made by name
(core/schema/nlme.json), with no Python object and no table a Python image publishes.

ONE BODY. The constructor values are read by nlme/settings_words.mojo (the door's `_parse` readings) into the NEW
words; every operation runs nlme/fit_entry.mojo (the door's RUN and PACK as typed Mojo) over THIS LIBRARY'S COLUMN,
chosen at compile time: the host column nlme/host_column.mojo `NlmeHostColumn` in a CPU library, the device column
nlme/device_column.mojo `NlmeDeviceColumn` in a GPU library (the bodies the door's routes and units run: nlme/
host_ops.mojo, nlme/device_ops.mojo). The subjects are the independent units: the host column runs them across the
host's cores, the device column on the GPU.

THE MEMBER ENTRY `nlme_member_v2` (core/member_abi.mojo), one kind (0):
  NEW        the NEW words (core/schema/nlme.json: nlme/settings_words.mojo NW_*, 220 and the refusal texts) are kept;
             nothing is refused (Python's constructor refuses nothing)
  FIT        x: ID and TIME (float32 rows x 2), y: DV; the keyword arrays AMT, EVID, MDV, RATE, CMT, SS, II, ADDL,
             COV as Python's fit takes them (option words: nlme/fit_entry.mojo NLME_KEYWORD_ITEMS, headers from word
             0); in a GPU library x and y also slots of its device (MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_Y_FIT: the records
             are then built there, nlme/records_device.mojo, and no row comes home). In the door's order: the constructor values' packed refusal, `nlme_request`, SAEM's values
             (method='saem'), the records, the column's fit; the fitted blocks below replace the state's
  PREDICT    no query: predict (option word 0: kind, 0 'ipred', 1 'pred'; the keyword arrays' headers from word 1);
             x ID and TIME, in a GPU library also a slot of its device (MEMBER_DEVICE_X_PREDICT: the records are then
             built there, nlme/records_device.mojo); dst n float32 values (n x 1 or 1 x n). Not fitted: NotFittedError, after the constructor
             values' checks (the door's order)
             query 0: simulate (option words 0 seed, 1 n_replicates, 0 None; the keyword arrays' headers from word 2);
             dst r x n float32, r = n_replicates or 1
             (the elements r * n in any rows x cols the caller sized); an unfitted state simulates from the initial
             estimates (the door's `_fitted_phi(required=False)`)
             query 1: to_nmtran of a state made by from_nmtran (lane lack-b3): the answer kept as export block
             + 37 (UTF-8) for the core's RESULT copy; from_nmtran is the named constructor
             "NonlinearMixedEffects.from_nmtran" (core/schema/nlme.json; its NEW words keep the control stream)
  OUTPUTS    PREDICT: one float32 column
  EXPORT     the fitted blocks MEMBER_BLOCK_FAMILY + 0 .. 28 and MEMBER_BLOCK_SCALARS (core/schema/nlme.json
             attributes; + 28 the fitted phi, the door's `_nlme_phi`, which predict and simulate read): by name, or by
             index 0 .. 29 (29 SCALARS). A fit of another method exports SAEM's five blocks empty (0 x 0)
  IMPORT     the same blocks back, MEMBER_IMPORT_DONE on the last: the state is fitted (save / load, lane S1)

WHAT IS NOT SERVED (refused in words, never different): a seed above 2**53 (the reader's float64 option word).
from_nmtran, to_nmtran, the nm_* attributes and nmtran_spec_ are served (lane lack-b3: the note above
NLME_BLOCK_NM_FIRST).

SECOND BINARY: compiled into the C library only. Its state store is a process slot by name,
`MojolearnNlmeMemberStoreV6` (core/member_store.mojo; a handle of another library's store is refused by the generation check of its own
store); the device column's DeviceContext is the family's one named slot (nlme/device_backend.mojo), shared safely
with a Python image of the family in the same process, as every nlme GPU image shares it today. Nothing here
publishes a member entry or a unit table (the unit tables are the Python images'; this library calls the columns'
bodies directly: no table is published twice).

Cost (AGENTS.md "Care"): NEW copies the words once. Each public call decodes the words (a few hundred, small loops
over the model's parameters) and runs `nlme_request` once, as the door's `_parse` does per call; the record table is
split once (one parallel pass over the rows); the fitted blocks are the door's PACK arrays, built once per fit.
Nothing per record in a serial loop; nothing per subject on the host but what the columns do.
"""
from std.memory import unsafe_memcpy
from core.abi.abi_core import MEMBER_GIL_FREE
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_HOME_HOST, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT,
    MEMBER_OP_PREDICT, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT,
    MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX,
    MEMBER_IMPORT_DONE, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.abi.abi_residency import MEMBER_DEVICE_X_PREDICT
from core.abi.abi_given import MEMBER_ROWS_TOGETHER
from core.abi.abi_residency import MEMBER_DEVICE_DST_PREDICT
from core.io.io_enter import MemberHanded
from core.io.io_core import member_handoff_route
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import member_call_at
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from nlme.fit import NlmeColumn
from nlme.host_column import NlmeHostColumn
from nlme.device_column import NlmeDeviceColumn
from nlme.saem_types import SaemSettings
from nlme.settings_words import NW_WORDS, NW_MODEL, NW_NCOV_NEEDED
from nlme.fit_entry import (
    NlmeFitted, NlmeRecordTable, nlme_request_of_words, nlme_is_saem, nlme_saem_of_words,
    nlme_record_table, nlme_fit_run, nlme_predict_run, nlme_simulate_run, NLME_F64_BLOCKS, NLME_F32_BLOCKS,
    NLME_MESSAGE_TEXTS, NLME_FIT_FIRST, NLME_PREDICT_FIRST, NLME_SIMULATE_FIRST,
)
from core.member_dtypes import MEMBER_U8
from core.member_dtypes import MEMBER_I64  # lane w1120c: spec_codes_' words
from std.memory import bitcast
from nlme.fit_entry import NlmeDataMade, nlme_data_run, nlme_data_run_handed
from std.memory import ArcPointer
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_Y_FIT  # lane w1180c: a fit's records in slots
from core.io.io_block import member_handoff_copy
from core.io.io_core import member_handoff_input, member_x_word
from core.io.io_enter import member_y_home
from core.io.io_core import member_word_view  # lane w1198: a keyword array in a slot (`_kept_of`)
from core.member_lent import member_given_slot
from nlme.fit_entry import NLME_KEYWORD_ITEMS
from core.member_predict_dst import MemberLeft
from nlme.records import NlmeRecords
from core.abi.abi_core import MEMBER_CAN_NOTICES, MEMBER_BLOCK_NOTICES  # lane w802: the fit's notice
from core.member_notices import MEMBER_NOTICE_WORDS
from core.nan_canon import nan_f64
from checks.numerics import identical_mul64  # the covariance step's own product (nlme/driver.mojo `_m`)
from nlme.nmtran import nmtran_parse
from nlme.nmtran_values import nmtran_words_text
from nlme.nmtran_fit_report import NmFitReport, nmtran_fit_report, nmtran_write_values

# lane w802: MEMBER_CAN_NOTICES, the fit's one notice (a point of the search at which a subject's dosing queue
# overflowed: core/member_notice_code_nlme_queue.mojo), exported by name as MEMBER_BLOCK_NOTICES
comptime _CAPABILITIES = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
                          | MEMBER_CAN_NOTICES | MEMBER_ROWS_TOGETHER)
comptime _CHUNK = 64
comptime _INDEX_SPAN = 16777216
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]

#: The query codes of PREDICT (core/schema/nlme.json "query")
comptime NLME_QUERY_SIMULATE = 0
comptime NLME_QUERY_TO_NMTRAN = 1
comptime NLME_QUERY_FROM_NMTRAN = 2

#: The export blocks (core/schema/nlme.json attributes): FAMILY + 0 .. 15 float64, + 16 .. 21 float32, + 22 / + 23 /
#: + 26 SAEM's float64, + 24 / + 25 SAEM's float32, + 27 the covariance message's code, + 28 the fitted phi
comptime NLME_BLOCK_SAEM_COV = 22
comptime NLME_BLOCK_SAEM_SE = 23
comptime NLME_BLOCK_SAEM_MEAN = 24
comptime NLME_BLOCK_SAEM_VAR = 25
comptime NLME_BLOCK_SAEM_HISTORY = 26
comptime NLME_BLOCK_MESSAGE = 27
comptime NLME_BLOCK_PHI = 28
comptime NLME_FAMILY_BLOCKS = 29
#: by index: 0 .. 28 the family blocks, 29 / 30 a from_nmtran state's stream and outputs (FAMILY + 39 / + 40, the
#: note below; 0 x 0 for any other state), 31 SCALARS
comptime NLME_BLOCK_COUNT = 32
comptime NLME_WALK_NM_STREAM = 29
comptime NLME_WALK_NM_WORDS = 30

#: A STATE MADE BY `NonlinearMixedEffects.from_nmtran` (lane lack-b3; core/schema/nlme.json, the named constructor;
#: nlme/nmtran_values.mojo): its NEW words keep the control stream's text, its directory and its specification's JSON
#: (texts 2, 3, 4 after the fixed words). Its fit adds the NONMEM-order outputs (nlme/nmtran_fit_report.mojo, the
#: door's `nmtran_pack_fit`), exported BY NAME (the save walk carries them packed: FAMILY + 39 / + 40), as the attributes of
#: core/schema/nlme.json: FAMILY + 29 nm_theta_, + 30 nm_theta_se_ (1 x t), + 31 nm_omega_, + 32 nm_omega_se_
#: (a x a), + 33 nm_sigma_, + 34 nm_sigma_se_ (b x b) float64, + 35 nm_parameter_names_ and + 36 nm_bounds_message_
#: (UTF-8, each NUL-ended, MEMBER_U8); + 37 to_nmtran's answer (UTF-8, PREDICT query 1 keeps it); + 38 nmtran_spec_
#: (the JSON, NUL-ended; readable unfitted, as Python sets it at construction). A state not made from a control
#: stream (or a fit whose model no longer matches it: only nm_bounds_message_) refuses them in Python's
#: AttributeError words.
comptime NLME_BLOCK_NM_FIRST = 29
comptime NLME_BLOCK_NM_NAMES = 35
comptime NLME_BLOCK_NM_MESSAGE = 36
comptime NLME_BLOCK_NM_TEXT = 37
comptime NLME_BLOCK_NM_SPEC = 38
comptime NLME_BLOCK_NM_END = 39
#: leftovers3 (lack-b3 doubt: a saved / loaded from_nmtran state lost nm_* and to_nmtran): the save walk carries a
#: from_nmtran state's kept stream and its last fit's NONMEM-order outputs, so a loaded state answers them as the saved
#: one did. FAMILY + 39 (UTF-8, MEMBER_U8): the control stream, its directory, nmtran_spec_'s JSON,
#: nm_bounds_message_ and each nm_parameter_names_ name, every one NUL-ended. FAMILY + 40 (float64): [nm_set, the six
#: blocks' rows, the six blocks' lengths, to_nmtran's value count, the name count], then the six blocks' values, then
#: to_nmtran's values. Both 0 x 0 for a state not made from a control stream.
comptime NLME_BLOCK_NM_STREAM = 39
comptime NLME_BLOCK_NM_WORDS = 40
#: lane w1116c: ofv_hessian_inverse_ (core/schema/nlme.json), BY NAME only: the inverse of the OFV's Hessian in the
#: reported parameters, J R^-1 J' (p x p float64), from the covariance step's R^-1 (the OFV's Hessian in phi over the
#: free entries, inverted) and J = d reported / d phi, whatever covariance_matrix was asked: 'sandwich' computes R
#: too. With covariance_matrix 'R' it is covariance_ / 2. Made at its first read (`_ofv_hinv_export`) and kept in the
#: state's f64 list after SAEM's blocks; a fixed parameter's row and column are NaN, as covariance_'s are.
comptime NLME_BLOCK_OFV_HINV = 41
comptime _F64_RINV = NLME_F64_BLOCKS + 3
comptime _F64_RJAC = NLME_F64_BLOCKS + 4
comptime _F64_HINV = NLME_F64_BLOCKS + 5
#: lane w1120c: WHAT A GRADIENT THROUGH THE FIT READS (nlme/rule_rows_nlme.mojo), BY NAME only, each made at its first
#: read and kept in the state's `data_f32` / `data_f64` until its next fit; never in a walk, never saved:
#:   + 42 ofv_data_gradient_ (1 x n float32): d OFV / d DV at the estimates, 0 for a record that is no observation
#:   + 43 ofv_mixed_derivative_ (p x n float32): d2 OFV / d(reported estimate) d DV, covariance_'s order of rows, NaN
#:        in the row of an estimate the fit held
#:   + 44 ofv_newton_decrement_ (1 x 2 float64): g' R^-1 g at the estimates, g = d OFV / d phi over the free entries
#:        and R the covariance step's Hessian: twice the objective a Newton step would still gain (0 at a stationary
#:        point), the stationarity measure in the fit's own coordinates, where gradient_ and R live; then the most of it
#:        a fit that its stopping rule ended has (nlme/driver.mojo `nlme_decrement_bound`)
#:   + 45 spec_codes_ (1 x 9 int64 words): [why not (0: the three above are answered), n records, p, k, c, q, OMEGA's
#:        parameters, SIGMA's parameters, the method's code]; `why not` a sum of NLME_DATA_* below. No engine run
#: + 42, + 43 and + 44 are made together by THE DATA RUN (`_data_made`: nlme/fit_entry.mojo `nlme_data_run`), a few
#: evaluations with the gradient on this library's column over the records the fit read, which the state keeps by
#: ownership (`records`: moved out of the fit, which dropped them before)
comptime NLME_BLOCK_DATA_GRADIENT = 42
comptime NLME_BLOCK_DATA_MIXED = 43
comptime NLME_BLOCK_DATA_DECREMENT = 44
comptime NLME_BLOCK_SPEC_CODES = 45
comptime NLME_BLOCK_DATA_END = 46
comptime _D32_GRADIENT = 0
comptime _D32_MIXED = 1
comptime _D64_CODES = 0
comptime _D64_DECREMENT = 1
comptime NLME_SPEC_CODES = 9
#: `spec_codes_` word 0: the method is SAEM (no objective of its own is minimised); the covariance step computed no R
#: matrix (covariance off, covariance_matrix 'S', a failed step); the state holds no records (loaded from its file)
comptime NLME_DATA_SAEM = 1
comptime NLME_DATA_NO_R = 2
comptime NLME_DATA_NO_RECORDS = 4

comptime _NOT_FITTED = "NotFittedError: This NonlinearMixedEffects instance is not fitted yet. Call 'fit' first."


# ---------------------------------------------------------------- the state store


struct NlmeMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var words: List[Float64]
    var fitted: Bool
    var imported: List[Bool]       # a restore's blocks seen (NLME_BLOCK_COUNT)
    var f64: List[List[Float64]]   # FAMILY + 0 .. 15, then SAEM's cov / se / history
    var f32: List[List[Float32]]   # FAMILY + 16 .. 21, then SAEM's cond mean / var
    var rows64: List[Int]
    var rows32: List[Int]
    var scalars: List[Float64]
    var message: List[Float64]
    var phi: List[Float64]
    var saem: Bool
    # lane lack-b3: a state made by from_nmtran (module note above NLME_BLOCK_NM_FIRST)
    var nm_text: String            # the control stream ("" : not made from one)
    var nm_base: String            # the directory its $DATA resolves against
    var nm_spec: List[UInt8]       # nmtran_spec_'s JSON, NUL-ended
    var nm_set: Bool               # the last fit's NONMEM-order outputs are held (its model matched the stream)
    var nm_f64: List[List[Float64]]  # nm_theta_ .. nm_sigma_se_
    var nm_rows: List[Int]
    var nm_names: List[UInt8]      # nm_parameter_names_, each NUL-ended
    var nm_message: List[UInt8]    # nm_bounds_message_, NUL-ended (held after every fit of such a state)
    var nm_values: List[Float64]   # what to_nmtran writes back
    var nm_out: List[UInt8]        # the last to_nmtran answer
    var nm_walk_bytes: List[UInt8]   # leftovers3: the save walk's FAMILY + 39 (built at its export)
    var nm_walk_words: List[Float64]  # leftovers3: the save walk's FAMILY + 40 (built at its export)
    # lane w1120c (the note above NLME_BLOCK_DATA_GRADIENT): the sorted records the last fit read, moved here from the fit,
    # and what was made of them at a first read (empty lists until then, and again after the next fit or a load)
    var records: NlmeRecords
    var data_f32: List[List[Float32]]  # ofv_data_gradient_, ofv_mixed_derivative_
    var data_f64: List[List[Float64]]  # spec_codes_ (int64 words), ofv_newton_decrement_
    # lane w1180c, a fit whose ID and TIME lay in a slot of the device: `records` holds the counts alone, and these the
    # state's own copies of ID and TIME and of DV in slots (THE LIFETIME RULE, core/member_abi.mojo: the carrier's go when
    # the fit returns) and the call's option words, which hold the keyword arrays: the data run builds the records there
    # again (`_kept_of`). Empty for a fit on host records and for one whose data run is not answered
    var there: List[ArcPointer[MemberLeft]]
    var options: List[Float64]

    def __init__(out self):
        self.there = List[ArcPointer[MemberLeft]]()
        self.options = List[Float64]()
        self.records = NlmeRecords()
        self.data_f32 = List[List[Float32]]()
        self.data_f64 = List[List[Float64]]()
        self.words = List[Float64]()
        self.fitted = False
        self.imported = List[Bool]()
        self.f64 = List[List[Float64]]()
        self.f32 = List[List[Float32]]()
        self.rows64 = List[Int]()
        self.rows32 = List[Int]()
        self.scalars = List[Float64]()
        self.message = List[Float64]()
        self.phi = List[Float64]()
        self.saem = False
        self.nm_text = String("")
        self.nm_base = String("")
        self.nm_spec = List[UInt8]()
        self.nm_set = False
        self.nm_f64 = List[List[Float64]]()
        self.nm_rows = List[Int]()
        self.nm_names = List[UInt8]()
        self.nm_message = List[UInt8]()
        self.nm_values = List[Float64]()
        self.nm_out = List[UInt8]()
        self.nm_walk_bytes = List[UInt8]()
        self.nm_walk_words = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# NlmeMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals;
# FREE's state is freed after the unlock; chunk 64 kept). V4: the store became MemberStoreTable[NlmeMemberSlot]
# (generation / live moved from the slot to the store's cell); name and version moved together.
# V3 / version 3 (hand-numbers, 2026-12-08): NlmeMemberSlot gained the NONMEM words `nm_text` .. `nm_walk_words`,
# which moved neither name nor version (core/shared_slot.mojo THE RULE; the name now carries the version).
# V5 (lane w1120c): NlmeMemberSlot gained `records`, `data_f32` and `data_f64`; name and version moved together.
# V6 (lane w1180c): NlmeMemberSlot gained `there` and `options`; name and version moved together.
comptime _STORE = MemberStore[NlmeMemberSlot, "MojolearnNlmeMemberStoreV6", 6, "NLME", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[NlmeMemberSlot, MutUntrackedOrigin]


def _mint(var words: List[Float64]) raises -> Int:
    """A new state holding the NEW words (built here, outside the store's lock)."""
    var state = NlmeMemberSlot()
    state.words = words^
    return _STORE.mint(state^)


# ---------------------------------------------------------------- the operations


def _records(slot: _SlotPtr, call: _CallPtr, with_dv: Bool, first: Int) raises -> NlmeRecordTable:
    """The call's records as the door's admitted columns (nlme/fit_entry.mojo): ID and TIME (x), DV (y, fit), and
    the keyword arrays AMT .. ADDL, COV in the method's option words from header word `first`."""
    ref x = call[].x
    if not x.given() or x.home != MEMBER_HOME_HOST or x.dtype != MEMBER_F32:
        raise Error("ValueError: mojolearn core C API: NonlinearMixedEffects takes X, the records' ID and TIME, as a "
                    "host float32 table (rows x 2)")
    var dv = 0
    var dv_rows = 0
    if with_dv and call[].y.given():
        ref y = call[].y
        if y.home != MEMBER_HOME_HOST or y.dtype != MEMBER_F32 or y.stride != y.cols or y.offset != 0:
            raise Error("ValueError: mojolearn core C API: NonlinearMixedEffects takes y, DV, as a host float32 vector")
        dv = y.data
        dv_rows = y.rows * y.cols
    var options = (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params != 0
    return nlme_record_table(x.data, x.rows, x.cols, x.stride, x.offset, dv, dv_rows, with_dv,
                             Int(slot[].words[NW_MODEL]), Int(slot[].words[NW_NCOV_NEEDED]),
                             call[].params if options else 0, call[].param_count if options else 0, first)


from core.member_call_words import member_option as _option


def _keep(slot: _SlotPtr, var fitted: NlmeFitted):
    """The fit's blocks into the state (replacing the previous fit's), the SAEM blocks empty for another method."""
    swap(slot[].f64, fitted.f64)
    swap(slot[].f32, fitted.f32)
    swap(slot[].rows64, fitted.rows64)
    swap(slot[].rows32, fitted.rows32)
    swap(slot[].scalars, fitted.scalars)
    swap(slot[].message, fitted.message)
    swap(slot[].phi, fitted.phi)
    slot[].saem = fitted.saem
    # audit w1120d: the records the fit read, moved in (the fit dropped them before: no copy, no pass over them); what the
    # data run made of the previous fit's goes
    swap(slot[].records, fitted.records)
    slot[].data_f32 = List[List[Float32]]()
    slot[].data_f64 = List[List[Float64]]()
    while len(slot[].f64) < NLME_F64_BLOCKS + 3:  # small-loop(SAEM's three float64 blocks of another method's fit)
        slot[].f64.append(List[Float64]())
        slot[].rows64.append(0)
    # lane w1116c: after them, the covariance step's R^-1 and d reported / d phi (moved in: no copy) and the place of
    # ofv_hessian_inverse_, made from the two at its first read (`_ofv_hinv_export`); by name only, never in a walk
    slot[].f64.append(List[Float64]())
    slot[].rows64.append(0)
    swap(slot[].f64[_F64_RINV], fitted.r_inv)
    slot[].f64.append(List[Float64]())
    slot[].rows64.append(0)
    swap(slot[].f64[_F64_RJAC], fitted.r_jac)
    slot[].f64.append(List[Float64]())
    slot[].rows64.append(0)
    while len(slot[].f32) < NLME_F32_BLOCKS + 2:  # small-loop(SAEM's two float32 blocks)
        slot[].f32.append(List[Float32]())
        slot[].rows32.append(0)
    slot[].fitted = True


def _kept_of(call: _CallPtr, mut options: List[Float64]) raises -> List[ArcPointer[MemberLeft]]:
    """What the data run of a fit whose ID and TIME lay in a slot reads (NlmeMemberSlot.there): the state's own copies, ID
    and TIME device to device, DV the same way or put there once from the caller's numbers, then every keyword array that
    was a slot, and the call's option words, which name those copies, into `options`. Once per such fit, after it."""
    var there = List[ArcPointer[MemberLeft]]()
    ref x = call[].x
    ref y = call[].y
    var n = y.rows * y.cols
    there.append(ArcPointer(MemberLeft(member_handoff_copy(call[].route, x))))
    if y.data < 0:
        there.append(ArcPointer(MemberLeft(member_handoff_copy(call[].route, y))))
    else:
        there.append(ArcPointer(MemberLeft(member_handoff_input(call[].route, y.data, n, 1))))
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params != 0 and call[].param_count > 0:
        options = List[Float64](length=call[].param_count, fill=0.0)
        unsafe_memcpy(dest=options.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].params), count=call[].param_count)
        for j in range(NLME_KEYWORD_ITEMS):  # small-loop(the nine keyword arrays' headers)
            # (lane w1198) one given as a slot of the call's, which goes with it: a copy of the state's own in its place
            var h = NLME_FIT_FIRST + 3 * j
            var word = member_given_slot(options[h]) if h + 3 <= len(options) else 0
            if word != 0:
                var kept = MemberLeft(member_handoff_copy(
                    call[].route, member_word_view(word, Int(options[h + 1]) * Int(options[h + 2]), 1)))
                options[h] = Float64(member_x_word(kept.slot.view()))
                there.append(ArcPointer(kept^))
    return there^


def _run_fit[C: NlmeColumn](slot: _SlotPtr, call: _CallPtr) raises:
    # the door's order (bindings/nlme_native_door.mojo `_nlme_fit`): the constructor values (packed refusal, then
    # nlme_request), SAEM's values, the records, the column's fit
    var req = nlme_request_of_words(slot[].words)
    var saem = nlme_is_saem(slot[].words)
    var sst = SaemSettings()
    if saem:
        sst = nlme_saem_of_words(slot[].words)
    var dv_home = List[Float32]()
    if call[].x.data >= 0:  # (DV in a slot beside records on the host: home, once, counted; the session lends no such pair)
        member_y_home(call, dv_home)
    var table = _records(slot, call, True, NLME_FIT_FIRST)
    var fitted = nlme_fit_run[C](req, saem, sst, table)
    var there = List[ArcPointer[MemberLeft]]()
    var options = List[Float64]()
    if table.x_word < 0 and not saem and len(fitted.r_inv) > 0:  # (`_data_why`: without R^-1 nothing asks for the records)
        there = _kept_of(call, options)
    _ = table^
    _ = len(dv_home)  # read through `call.y` above
    if slot[].nm_text.byte_length() > 0:
        # a state made by from_nmtran: the door's `nmtran_pack_fit` (lane lack-b3), once per fit, over the fit's own
        # reported vector, standard errors, covariance and phi (the door parsed the kept text at every fit too)
        _nm_keep(slot, nmtran_fit_report(nmtran_parse(slot[].nm_text, slot[].nm_base), req.sh, fitted.rep,
                                         fitted.se, fitted.f64[8], fitted.phi))
    _keep(slot, fitted^)
    swap(slot[].there, there)  # (the previous fit's go with this frame)
    swap(slot[].options, options)


def _nul_ended(mut bytes: List[UInt8], text: String):
    """`text`'s UTF-8 bytes appended, then a NUL (a TEXT block value: survival/survival_member.mojo's form)."""
    var b = text.as_bytes()
    for i in range(len(b)):  # small-loop(the bytes of one name or message, once per fit)
        bytes.append(b[i])
    bytes.append(UInt8(0))


def _nm_keep(slot: _SlotPtr, var rp: NmFitReport):
    """The NONMEM-order outputs of this fit into the state (replacing the previous fit's); a fit whose model no
    longer matches the stream keeps only the message, as the door sets nm_bounds_message_ alone."""
    # care-trees-stats: the last save walk's packed blocks describe the previous fit; dropped here so an export of
    # FAMILY + 40 by name after this fit packs again instead of answering the stale words (`_export`'s length test)
    slot[].nm_walk_bytes = List[UInt8]()
    slot[].nm_walk_words = List[Float64]()
    slot[].nm_message = List[UInt8]()
    _nul_ended(slot[].nm_message, rp.message)
    slot[].nm_set = rp.matched
    slot[].nm_out = List[UInt8]()
    if not rp.matched:
        slot[].nm_f64 = List[List[Float64]]()
        slot[].nm_rows = List[Int]()
        slot[].nm_names = List[UInt8]()
        slot[].nm_values = List[Float64]()
        return
    var blocks = List[List[Float64]](capacity=6)
    blocks.append(List[Float64]())
    swap(blocks[0], rp.theta)
    blocks.append(List[Float64]())
    swap(blocks[1], rp.theta_se)
    blocks.append(List[Float64]())
    swap(blocks[2], rp.omega)
    blocks.append(List[Float64]())
    swap(blocks[3], rp.omega_se)
    blocks.append(List[Float64]())
    swap(blocks[4], rp.sigma)
    blocks.append(List[Float64]())
    swap(blocks[5], rp.sigma_se)
    var rows: List[Int] = [1, 1, rp.n_eta, rp.n_eta, rp.n_eps, rp.n_eps]
    swap(slot[].nm_f64, blocks)
    swap(slot[].nm_rows, rows)
    var names = List[UInt8]()
    for i in range(len(rp.names)):  # driver-loop: over the THETA, OMEGA and SIGMA names
        _nul_ended(names, rp.names[i])
    swap(slot[].nm_names, names)
    swap(slot[].nm_values, rp.values)


def _write_dst(call: _CallPtr, values: List[Float32], what: String) raises:
    """The float32 output into the caller's dst (its elements must be the output's: rows x cols any shape)."""
    ref dst = call[].dst
    if not dst.given() or dst.home != MEMBER_HOME_HOST or dst.dtype != MEMBER_F32:
        raise Error("ValueError: mojolearn core C API: NonlinearMixedEffects." + what + " writes a host float32 dst")
    var n = len(values)
    if dst.rows * dst.cols != n or (dst.stride != dst.cols and dst.rows > 1) or dst.offset != 0:
        raise Error("ValueError: mojolearn core C API: NonlinearMixedEffects." + what + " writes " + String(n)
                    + " float32 values into a dense dst; got " + String(dst.rows) + " x " + String(dst.cols))
    if n > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dst.data), src=values.unsafe_ptr(), count=n)


def _run_predict[C: NlmeColumn](slot: _SlotPtr, call: _CallPtr) raises:
    # the door's order (`_nlme_predict`): the constructor values, the fitted check, kind, the records
    var req = nlme_request_of_words(slot[].words)
    if not slot[].fitted:
        raise Error(_NOT_FITTED)
    var pred = _option(call, 0, 0.0) == 1.0
    var table = _records(slot, call, False, NLME_PREDICT_FIRST)
    var into = min(call[].dst.data, 0)  # (audit w1041a: a slot's word, opened by the entry; 0 for a host dst)
    if into < 0 and call[].dst.rows * call[].dst.cols != call[].x.rows:
        raise Error("ValueError: mojolearn core C API: NonlinearMixedEffects.predict writes " + String(call[].x.rows)
                    + " float32 values into a slot; got " + String(call[].dst.rows) + " x " + String(call[].dst.cols))
    var fitted = NlmeFitted()
    # the fitted phi, ids and etas read in place (moved, never copied), given back below (care-trees-stats: phi was
    # copied per predict call)
    swap(fitted.phi, slot[].phi)
    swap(fitted.f32, slot[].f32)
    try:
        var out = nlme_predict_run[C](req^, table, fitted, pred, into)
        swap(fitted.phi, slot[].phi)
        swap(fitted.f32, slot[].f32)
        if into == 0:
            _write_dst(call, out, "predict")
    except error:
        if len(fitted.f32) > 0 or len(fitted.phi) > 0:
            swap(fitted.phi, slot[].phi)
            swap(fitted.f32, slot[].f32)
        raise error^
    _ = table^


def _run_simulate[C: NlmeColumn](slot: _SlotPtr, call: _CallPtr) raises:
    # the door's order (`_nlme_simulate`): the constructor values, the fitted phi when fitted, seed, n_replicates
    # (checked by the schema's call stage, its keywords' words), the records, the size
    var req = nlme_request_of_words(slot[].words)
    var seed = Int(_option(call, 0, 0.0))
    var reps = Int(_option(call, 1, 0.0))
    var table = _records(slot, call, False, NLME_SIMULATE_FIRST)
    # the fitted phi read in place (care-trees-stats: it was copied per simulate call); empty when not fitted
    var none = List[Float64]()
    var out: List[Float32]
    if slot[].fitted:
        out = nlme_simulate_run[C](req^, table, slot[].phi, seed, reps if reps >= 1 else 1)
    else:
        out = nlme_simulate_run[C](req^, table, none, seed, reps if reps >= 1 else 1)
    _ = table^
    _write_dst(call, out, "simulate")


def _column_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """This library's column (module note), chosen at compile time."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _run_fit[NlmeHostColumn](slot, call)
    else:
        _run_fit[NlmeDeviceColumn](slot, call)


def _column_predict(slot: _SlotPtr, call: _CallPtr) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _run_predict[NlmeHostColumn](slot, call)
    else:
        _run_predict[NlmeDeviceColumn](slot, call)


def _column_simulate(slot: _SlotPtr, call: _CallPtr) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _run_simulate[NlmeHostColumn](slot, call)
    else:
        _run_simulate[NlmeDeviceColumn](slot, call)


# ---------------------------------------------------------------- export / import


def _block_of(call: _CallPtr) raises -> Int:
    """The block the call names (a name, or with MEMBER_BLOCK_BY_INDEX an index 0 .. NLME_BLOCK_COUNT - 1)."""
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= NLME_BLOCK_COUNT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a NonlinearMixedEffects member has " + String(NLME_BLOCK_COUNT) + " blocks")
        if block == NLME_BLOCK_COUNT - 1:
            block = MEMBER_BLOCK_SCALARS
        elif block == NLME_WALK_NM_STREAM:
            block = MEMBER_BLOCK_FAMILY + NLME_BLOCK_NM_STREAM
        elif block == NLME_WALK_NM_WORDS:
            block = MEMBER_BLOCK_FAMILY + NLME_BLOCK_NM_WORDS
        else:
            block = MEMBER_BLOCK_FAMILY + block
    var nm_walk = (block == MEMBER_BLOCK_FAMILY + NLME_BLOCK_NM_STREAM
                   or block == MEMBER_BLOCK_FAMILY + NLME_BLOCK_NM_WORDS)
    if block != MEMBER_BLOCK_SCALARS and not nm_walk and (block < MEMBER_BLOCK_FAMILY
                                                          or block >= MEMBER_BLOCK_FAMILY + NLME_FAMILY_BLOCKS):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a NonlinearMixedEffects member has no block " + String(block))
    return block


def _f64_at(k: Int) -> Int:
    """The f64 list of family block k (-1: not a float64 block)."""
    if k < NLME_F64_BLOCKS:
        return k
    if k == NLME_BLOCK_SAEM_COV:
        return NLME_F64_BLOCKS
    if k == NLME_BLOCK_SAEM_SE:
        return NLME_F64_BLOCKS + 1
    if k == NLME_BLOCK_SAEM_HISTORY:
        return NLME_F64_BLOCKS + 2
    return -1


def _f32_at(k: Int) -> Int:
    """The f32 list of family block k (-1: not a float32 block)."""
    if k >= NLME_F64_BLOCKS and k < NLME_F64_BLOCKS + NLME_F32_BLOCKS:
        return k - NLME_F64_BLOCKS
    if k == NLME_BLOCK_SAEM_MEAN:
        return NLME_F32_BLOCKS
    if k == NLME_BLOCK_SAEM_VAR:
        return NLME_F32_BLOCKS + 1
    return -1


def _view64(values: List[Float64], rows: Int) -> MemberMatrix:
    var n = len(values)
    if n == 0 or rows <= 0:
        return MemberMatrix(Int(values.unsafe_ptr()), 0, 0, MEMBER_F64)
    return MemberMatrix(Int(values.unsafe_ptr()), rows, n // rows, MEMBER_F64)


def _view32(values: List[Float32], rows: Int) -> MemberMatrix:
    var n = len(values)
    if n == 0 or rows <= 0:
        return MemberMatrix(Int(values.unsafe_ptr()), 0, 0, MEMBER_F32)
    return MemberMatrix(Int(values.unsafe_ptr()), rows, n // rows, MEMBER_F32)


def _nm_attribute(k: Int) -> String:
    var names: List[String] = ["nm_theta_", "nm_theta_se_", "nm_omega_", "nm_omega_se_", "nm_sigma_", "nm_sigma_se_",
                               "nm_parameter_names_", "nm_bounds_message_", "to_nmtran", "nmtran_spec_"]
    return names[k - NLME_BLOCK_NM_FIRST].copy()


def _bytes_view(bytes: List[UInt8]) -> MemberMatrix:
    """A UTF-8 block as a host view the state owns (1 x its bytes, MEMBER_U8; empty: 0 x 0)."""
    var n = len(bytes)
    return MemberMatrix(Int(bytes.unsafe_ptr()), 1 if n > 0 else 0, n, MEMBER_U8)


def _nm_export(slot: _SlotPtr, call: _CallPtr, k: Int) raises:
    """A state made by from_nmtran: its NONMEM-order outputs (module note above NLME_BLOCK_NM_FIRST), by name. Python's
    AttributeError where the attribute is not set: a state not made from a control stream, or (but for
    nm_bounds_message_) a fit whose model no longer matched it. Once per attribute read: a view, no copy."""
    var missing = "AttributeError: 'NonlinearMixedEffects' object has no attribute '" + _nm_attribute(k) + "'"
    if slot[].nm_text.byte_length() == 0:
        if k == NLME_BLOCK_NM_TEXT:
            raise Error("ValueError: to_nmtran writes the control stream of an estimator made by "
                        + "NonlinearMixedEffects.from_nmtran")
        raise Error(missing)
    if k == NLME_BLOCK_NM_SPEC:
        call[].dst = _bytes_view(slot[].nm_spec)
    elif k == NLME_BLOCK_NM_TEXT:
        call[].dst = _bytes_view(slot[].nm_out)
    elif not slot[].fitted:
        raise Error(missing)  # Python sets them at its fit: unfitted, the attribute is absent
    elif k == NLME_BLOCK_NM_MESSAGE:
        call[].dst = _bytes_view(slot[].nm_message)
    elif not slot[].nm_set:
        raise Error(missing)
    elif k == NLME_BLOCK_NM_NAMES:
        call[].dst = _bytes_view(slot[].nm_names)
    else:
        var i = k - NLME_BLOCK_NM_FIRST
        call[].dst = _view64(slot[].nm_f64[i], slot[].nm_rows[i])
    call[].block = MEMBER_BLOCK_FAMILY + k
    call[].out_cols = NLME_BLOCK_COUNT


def _to_nmtran(slot: _SlotPtr, call: _CallPtr) raises:
    """to_nmtran (PREDICT query 1; the door's `nmtran_to`): the control stream with the final estimates, kept as
    block + 37 for the core's RESULT copy (core/schema/nlme.json "outputs"). The door's refusals, in its order. Once per
    call: the parse of the kept text and the write (the door's)."""
    if slot[].nm_text.byte_length() == 0:
        raise Error("ValueError: to_nmtran writes the control stream of an estimator made by "
                    + "NonlinearMixedEffects.from_nmtran")
    if not slot[].fitted or not slot[].nm_set:
        raise Error(_NOT_FITTED)
    var text = nmtran_write_values(nmtran_parse(slot[].nm_text, slot[].nm_base), slot[].nm_values)
    var b = text.as_bytes()
    var out = List[UInt8](capacity=len(b))
    for i in range(len(b)):  # small-loop(the control stream's bytes, once per call)
        out.append(b[i])
    swap(slot[].nm_out, out)


def _nm_walk_pack(slot: _SlotPtr):
    """The save walk's two from_nmtran blocks (note at NLME_BLOCK_NM_STREAM) into the slot (empty for a state not made
    from a control stream). Once per save walk: the kept texts and the last fit's outputs, copied once."""
    var bytes = List[UInt8]()
    var words = List[Float64]()
    if slot[].nm_text.byte_length() > 0:
        _nul_ended(bytes, slot[].nm_text)
        _nul_ended(bytes, slot[].nm_base)
        for i in range(len(slot[].nm_spec)):  # small-loop(the spec JSON's bytes, NUL-ended already)
            bytes.append(slot[].nm_spec[i])
        if len(slot[].nm_spec) == 0:
            bytes.append(UInt8(0))
        for i in range(len(slot[].nm_message)):  # small-loop(the message's bytes, NUL-ended)
            bytes.append(slot[].nm_message[i])
        if len(slot[].nm_message) == 0:
            bytes.append(UInt8(0))
        var n_names = 0
        for i in range(len(slot[].nm_names)):  # small-loop(the names' bytes, each NUL-ended)
            bytes.append(slot[].nm_names[i])
            if slot[].nm_names[i] == UInt8(0):
                n_names += 1
        var blocks = len(slot[].nm_f64)
        words.append(1.0 if slot[].nm_set else 0.0)
        for i in range(6):  # small-loop(the six NONMEM-order blocks' rows)
            words.append(Float64(slot[].nm_rows[i]) if i < blocks else 0.0)
        for i in range(6):  # small-loop(their lengths)
            words.append(Float64(len(slot[].nm_f64[i])) if i < blocks else 0.0)
        words.append(Float64(len(slot[].nm_values)))
        words.append(Float64(n_names))
        for i in range(blocks):  # small-loop(the six blocks)
            for j in range(len(slot[].nm_f64[i])):  # small-loop(one block's values: a few parameters)
                words.append(slot[].nm_f64[i][j])
        for j in range(len(slot[].nm_values)):  # small-loop(to_nmtran's values)
            words.append(slot[].nm_values[j])
    swap(slot[].nm_walk_bytes, bytes)
    swap(slot[].nm_walk_words, words)


def _nul_texts(data: Int, count: Int) -> List[String]:
    """The NUL-ended UTF-8 texts of a block, in order."""
    var out = List[String]()
    var bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=data)
    var start = 0
    for i in range(count):  # small-loop(a kept stream's bytes, once per load)
        if bytes[unsafe_offset=i] == UInt8(0):
            var piece = List[UInt8](capacity=i - start)
            for j in range(start, i):  # small-loop(one text's bytes)
                piece.append(bytes[unsafe_offset=j])
            out.append(String(StringSlice(unsafe_from_utf8=Span(piece))))
            start = i + 1
    return out^


def _nm_walk_unpack(slot: _SlotPtr, texts: List[String], words: List[Float64]) raises:
    """A loaded from_nmtran state's stream and outputs (`_nm_walk_pack`'s blocks) back into the slot."""
    if len(texts) < 4 or len(words) < 15:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a NonlinearMixedEffects from_nmtran block is malformed")
    slot[].nm_text = texts[0].copy()
    slot[].nm_base = texts[1].copy()
    slot[].nm_spec = List[UInt8]()
    _nul_ended(slot[].nm_spec, texts[2])
    slot[].nm_message = List[UInt8]()
    _nul_ended(slot[].nm_message, texts[3])
    slot[].nm_set = words[0] != 0.0
    var n_names = Int(words[14])
    slot[].nm_names = List[UInt8]()
    for i in range(n_names):  # small-loop(the parameter names)
        if 4 + i >= len(texts):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a NonlinearMixedEffects from_nmtran block is malformed")
        _nul_ended(slot[].nm_names, texts[4 + i])
    var at = 15
    var blocks = List[List[Float64]]()
    var rows = List[Int]()
    for b in range(6):  # small-loop(the six NONMEM-order blocks)
        var n = Int(words[7 + b])
        if at + n > len(words):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a NonlinearMixedEffects from_nmtran block is malformed")
        var values = List[Float64](capacity=n)
        for j in range(n):  # small-loop(one block's values)
            values.append(words[at + j])
        at += n
        blocks.append(values^)
        rows.append(Int(words[1 + b]))
    var nv = Int(words[13])
    if at + nv > len(words):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a NonlinearMixedEffects from_nmtran block is malformed")
    var values = List[Float64](capacity=nv)
    for j in range(nv):  # small-loop(to_nmtran's values)
        values.append(words[at + j])
    if slot[].nm_set:
        swap(slot[].nm_f64, blocks)
        swap(slot[].nm_rows, rows)
        swap(slot[].nm_values, values)
    else:
        slot[].nm_f64 = List[List[Float64]]()
        slot[].nm_rows = List[Int]()
        slot[].nm_values = List[Float64]()
    slot[].nm_out = List[UInt8]()


def _ofv_hinv_export(slot: _SlotPtr, call: _CallPtr) raises:
    """ofv_hessian_inverse_ (the note above NLME_BLOCK_OFV_HINV), made at its first read after a fit and kept: H =
    J F J', F the covariance step's R^-1 placed at the free entries of phi (zero elsewhere) and J = d reported / d
    phi; then NaN in a fixed parameter's row and column. The free entries are those whose variance in covariance_
    is a number (the step leaves NaN at a fixed one). Refused in Python's AttributeError words where the step computed
    no R. Once per fit at most: p <= 30, three p x p passes."""
    var absent = ("AttributeError: 'NonlinearMixedEffects' object has no attribute 'ofv_hessian_inverse_': it is "
                  + "made by a fit whose covariance step computed the R matrix (covariance=True with "
                  + "covariance_matrix 'sandwich' or 'R', and a step that succeeded); a model loaded from its file "
                  + "does not hold it")
    if len(slot[].f64) <= _F64_HINV or len(slot[].f64[_F64_RINV]) == 0 or len(slot[].f64[_F64_RJAC]) == 0:
        raise Error(absent)
    if len(slot[].f64[_F64_HINV]) == 0:
        var p = slot[].rows64[8]  # covariance_'s rows
        ref cov = slot[].f64[8]
        ref rinv = slot[].f64[_F64_RINV]
        ref jac = slot[].f64[_F64_RJAC]
        var free = List[Int]()
        for i in range(p):  # small-loop(the outer parameters, p <= 30)
            if cov[i * p + i] == cov[i * p + i]:
                free.append(i)
        var n = len(free)
        if p < 1 or len(cov) != p * p or len(jac) != p * p or len(rinv) != n * n:
            raise Error("RuntimeError: mojolearn core: NonlinearMixedEffects: the covariance step's R matrix holds "
                        + String(len(rinv)) + " words for " + String(n) + " free of " + String(p) + " parameters")
        var placed = List[Float64](length=p * p, fill=Float64(0.0))
        for a in range(n):  # small-loop(the free parameters)
            for b in range(n):  # small-loop(the free parameters)
                placed[free[a] * p + free[b]] = rinv[a * n + b]
        var left = List[Float64](length=p * p, fill=Float64(0.0))
        for i in range(p):  # small-loop(p x p x p, p <= 30: J F)
            for j in range(p):  # small-loop(the outer parameters)
                var acc = Float64(0.0)
                for k in range(p):  # small-loop(the outer parameters)
                    acc = acc + identical_mul64(jac[i * p + k], placed[k * p + j])
                left[i * p + j] = acc
        var made = List[Float64](length=p * p, fill=Float64(0.0))
        var nan = nan_f64()
        for i in range(p):  # small-loop(p x p x p: (J F) J')
            var held = cov[i * p + i] != cov[i * p + i]
            for j in range(p):  # small-loop(the outer parameters)
                var acc = Float64(0.0)
                for k in range(p):  # small-loop(the outer parameters)
                    acc = acc + identical_mul64(left[i * p + k], jac[j * p + k])
                made[i * p + j] = nan if held or cov[j * p + j] != cov[j * p + j] else acc
        swap(slot[].f64[_F64_HINV], made)
        slot[].rows64[_F64_HINV] = p
    call[].dst = _view64(slot[].f64[_F64_HINV], slot[].rows64[_F64_HINV])
    call[].block = MEMBER_BLOCK_FAMILY + NLME_BLOCK_OFV_HINV


def _data_why(slot: _SlotPtr) -> Int:
    """`spec_codes_` word 0 (the note above NLME_DATA_SAEM): why the data run's attributes are not answered, 0 where they
    are. A few compares of what the state holds."""
    var why = 0
    if slot[].saem:
        why |= NLME_DATA_SAEM
    if len(slot[].f64) <= _F64_HINV or len(slot[].f64[_F64_RINV]) == 0:
        why |= NLME_DATA_NO_R
    if slot[].records.n_rec <= 0 and not slot[].saem:  # (a SAEM fit keeps none: its own word says why)
        why |= NLME_DATA_NO_RECORDS
    return why


def _data_refusal(why: Int, name: String) -> String:
    """Python's AttributeError for an attribute the data run makes, in words that say which fits make it. Error path."""
    var text = "AttributeError: 'NonlinearMixedEffects' object has no attribute '" + name + "': "
    if (why & NLME_DATA_NO_RECORDS) != 0:
        return text + ("it is made from the records of the fit that made this state, which a model loaded from its "
                       + "file does not hold: fit it again")
    if (why & NLME_DATA_SAEM) != 0:
        return text + ("a SAEM fit minimises no objective function value of its own, so there is none to "
                       + "differentiate in the observations: fit with method 'fo', 'foce', 'focei' or 'laplace'")
    return text + ("it is made by a fit whose covariance step computed the R matrix (covariance=True with "
                   + "covariance_matrix 'sandwich' or 'R', and a step that succeeded)")


def _data_lists(slot: _SlotPtr):
    """The places of what a first read makes (empty until made)."""
    while len(slot[].data_f32) < 2:  # small-loop(two places, once per fitted state)
        slot[].data_f32.append(List[Float32]())
    while len(slot[].data_f64) < 2:  # small-loop(two places)
        slot[].data_f64.append(List[Float64]())


def _data_codes(slot: _SlotPtr) raises:
    """spec_codes_ (the note above NLME_BLOCK_DATA_GRADIENT), made at its first read and kept: nine whole numbers as
    int64 words, read off the state and its constructor values. No engine run; once per fitted state (the constructor
    values are decoded once more, as every public call decodes them)."""
    _data_lists(slot)
    if len(slot[].data_f64[_D64_CODES]) > 0:
        return
    var req = nlme_request_of_words(slot[].words)
    var numbers: List[Int] = [_data_why(slot), slot[].records.n_rec, req.sh.p, req.sh.k, req.sh.c, req.sh.q, req.sh.nom,
                              req.sh.nsig, req.method]
    var codes = List[Float64](capacity=NLME_SPEC_CODES)
    for j in range(NLME_SPEC_CODES):  # small-loop(nine numbers)
        codes.append(bitcast[DType.float64](UInt64(numbers[j])))
    swap(slot[].data_f64[_D64_CODES], codes)


def _data_made[C: NlmeColumn](slot: _SlotPtr, name: String) raises:
    """ofv_data_gradient_, ofv_mixed_derivative_ and ofv_newton_decrement_ (the note above NLME_BLOCK_DATA_GRADIENT), made
    together at the first read of any of them and kept: THE DATA RUN on this library's column (nlme/fit_entry.mojo
    `nlme_data_run`: a few evaluations with the gradient over the records the fit read, at the fitted estimates and from
    the fitted etas), then the Newton decrement g' R^-1 g from that run's own gradient in phi and the covariance step's
    R^-1 (the free entries, in their order: `_ofv_hinv_export`'s), beside the most of it the fit's stopping rule leaves.
    Refused in Python's AttributeError words where `spec_codes_` says why. A caller who never reads one of the three pays
    nothing."""
    _data_lists(slot)
    if len(slot[].data_f32[_D32_GRADIENT]) > 0:
        return
    var why = _data_why(slot)
    if why != 0:
        raise Error(_data_refusal(why, name))
    var req = nlme_request_of_words(slot[].words)
    var p = req.sh.p
    var made: NlmeDataMade
    if len(slot[].there) > 0:  # (lane w1180c: the fit's records lay on the device, and are built there again)
        ref rows = slot[].there[0][].slot
        var table = nlme_record_table(member_x_word(rows.view()), rows.rows, rows.cols, rows.cols, 0,
                                      member_x_word(slot[].there[1][].slot.view()), rows.rows, True,
                                      Int(slot[].words[NW_MODEL]), Int(slot[].words[NW_NCOV_NEEDED]),
                                      Int(slot[].options.unsafe_ptr()) if len(slot[].options) > 0 else 0,
                                      len(slot[].options), NLME_FIT_FIRST)
        made = nlme_data_run_handed[C](req^, table, slot[].phi, slot[].f32[1], slot[].f32[0])
    else:
        made = nlme_data_run[C](req^, slot[].records, slot[].phi, slot[].f32[1], slot[].f32[0])
    var n = len(made.free)
    if len(slot[].f64[_F64_RINV]) != n * n or len(made.grad) != p:
        raise Error("RuntimeError: mojolearn core: NonlinearMixedEffects: the covariance step's R matrix holds "
                    + String(len(slot[].f64[_F64_RINV])) + " words for " + String(n) + " free of " + String(p)
                    + " parameters")
    var decrement = Float64(0.0)
    for a in range(n):  # small-loop(the free estimates, n <= 30)
        for b in range(n):  # small-loop(the free estimates)
            decrement = decrement + identical_mul64(
                identical_mul64(made.grad[made.free[a]], slot[].f64[_F64_RINV][a * n + b]), made.grad[made.free[b]])
    var measured: List[Float64] = [decrement, made.bound]
    swap(slot[].data_f32[_D32_GRADIENT], made.gradient)
    swap(slot[].data_f32[_D32_MIXED], made.mixed)
    swap(slot[].data_f64[_D64_DECREMENT], measured)


def _data_export(slot: _SlotPtr, call: _CallPtr, k: Int) raises:
    """One of the attributes a gradient through the fit reads (the note above NLME_BLOCK_DATA_GRADIENT), by name: a view
    of words the state keeps, made at this read if it is the first."""
    if k == NLME_BLOCK_SPEC_CODES:
        _data_codes(slot)
        call[].dst = MemberMatrix(Int(slot[].data_f64[_D64_CODES].unsafe_ptr()), 1, NLME_SPEC_CODES, MEMBER_I64)
    else:
        var name = String("ofv_data_gradient_")
        if k == NLME_BLOCK_DATA_MIXED:
            name = String("ofv_mixed_derivative_")
        elif k == NLME_BLOCK_DATA_DECREMENT:
            name = String("ofv_newton_decrement_")
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _data_made[NlmeHostColumn](slot, name)
        else:
            _data_made[NlmeDeviceColumn](slot, name)
        if k == NLME_BLOCK_DATA_GRADIENT:
            call[].dst = _view32(slot[].data_f32[_D32_GRADIENT], 1)
        elif k == NLME_BLOCK_DATA_MIXED:
            call[].dst = _view32(slot[].data_f32[_D32_MIXED], len(slot[].data_f32[_D32_MIXED]) // max(1, slot[].records.n_rec))
        else:
            call[].dst = _view64(slot[].data_f64[_D64_DECREMENT], 1)
    call[].block = MEMBER_BLOCK_FAMILY + k


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one fitted block; the slot owns the words until this state's next fit, import or free."""
    var named = call[].block - MEMBER_BLOCK_FAMILY
    if ((call[].flags & MEMBER_BLOCK_BY_INDEX) == 0 and named >= NLME_BLOCK_NM_FIRST
            and named < NLME_BLOCK_NM_END):
        _nm_export(slot, call, named)  # lane lack-b3: one compare pair on every other export
        return
    if not slot[].fitted:
        raise Error(_NOT_FITTED)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0 and named >= NLME_BLOCK_OFV_HINV and named < NLME_BLOCK_DATA_END:
        # lane w1116c, lane w1120c: the blocks made at a first read, by name; one compare on every other export (two
        # for a block numbered above them)
        if named == NLME_BLOCK_OFV_HINV:
            _ofv_hinv_export(slot, call)
        else:
            _data_export(slot, call, named)
        return
    var block = _block_of(call)
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == MEMBER_BLOCK_FAMILY + NLME_BLOCK_NM_STREAM:
        _nm_walk_pack(slot)  # leftovers3: built once per walk (the stream block comes first)
        call[].dst = _bytes_view(slot[].nm_walk_bytes)
    elif block == MEMBER_BLOCK_FAMILY + NLME_BLOCK_NM_WORDS:
        if len(slot[].nm_walk_words) == 0 and slot[].nm_text.byte_length() > 0:
            _nm_walk_pack(slot)
        call[].dst = _view64(slot[].nm_walk_words, 1)
    else:
        var k = block - MEMBER_BLOCK_FAMILY
        var i64 = _f64_at(k)
        var i32 = _f32_at(k)
        if i64 >= 0:
            call[].dst = _view64(slot[].f64[i64], slot[].rows64[i64])
        elif i32 >= 0:
            call[].dst = _view32(slot[].f32[i32], slot[].rows32[i32])
        elif k == NLME_BLOCK_MESSAGE:
            if Int(slot[].message[0]) < 0 or Int(slot[].message[0]) >= NLME_MESSAGE_TEXTS:
                raise Error("RuntimeError: mojolearn core: the covariance step's message is not one the schema lists")
            call[].dst = MemberMatrix(Int(slot[].message.unsafe_ptr()), 1, 1, MEMBER_F64)
        else:
            call[].dst = MemberMatrix(Int(slot[].phi.unsafe_ptr()), 1, len(slot[].phi), MEMBER_F64)
    call[].block = block
    call[].out_cols = NLME_BLOCK_COUNT


def _import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE (on the last) checks every block was given: the state is fitted."""
    if len(slot[].imported) != NLME_BLOCK_COUNT:
        # a restore starts: the previous fit goes
        slot[].fitted = False
        slot[].imported = List[Bool](length=NLME_BLOCK_COUNT, fill=False)
        slot[].f64 = List[List[Float64]](length=NLME_F64_BLOCKS + 3, fill=List[Float64]())
        slot[].f32 = List[List[Float32]](length=NLME_F32_BLOCKS + 2, fill=List[Float32]())
        slot[].rows64 = List[Int](length=NLME_F64_BLOCKS + 3, fill=0)
        slot[].rows32 = List[Int](length=NLME_F32_BLOCKS + 2, fill=0)
        slot[].scalars = List[Float64](length=17, fill=0.0)
        slot[].message = List[Float64](length=1, fill=0.0)
        slot[].phi = List[Float64]()
        slot[].saem = nlme_is_saem(slot[].words)
        # lane w1120c: a loaded state holds no records of a fit and nothing made of them
        slot[].records = NlmeRecords()
        slot[].there = List[ArcPointer[MemberLeft]]()
        slot[].options = List[Float64]()
        slot[].data_f32 = List[List[Float32]]()
        slot[].data_f64 = List[List[Float64]]()
    var block = call[].block
    var empty = call[].x.rows == 0 or call[].x.cols == 0
    var count = call[].x.rows * call[].x.cols
    if block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or count != 17:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the NonlinearMixedEffects scalars block is 17 host float64 words")
        unsafe_memcpy(dest=slot[].scalars.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=17)
        slot[].imported[NLME_BLOCK_COUNT - 1] = True
    elif block == MEMBER_BLOCK_FAMILY + NLME_BLOCK_NM_STREAM:
        # leftovers3: a from_nmtran state's kept stream (unpacked with its outputs at MEMBER_IMPORT_DONE)
        if not empty and not call[].x.dense_host(MEMBER_U8):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: NonlinearMixedEffects block " + String(block) + " is host UTF-8")
        var bytes = List[UInt8](length=count, fill=UInt8(0))
        if count > 0:
            unsafe_memcpy(dest=bytes.unsafe_ptr(), src=MutPointer[UInt8, MutUntrackedOrigin](
                unsafe_from_address=call[].x.data), count=count)
        slot[].nm_walk_bytes = bytes^
        slot[].imported[NLME_WALK_NM_STREAM] = True
    elif block == MEMBER_BLOCK_FAMILY + NLME_BLOCK_NM_WORDS:
        if not empty and not call[].x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: NonlinearMixedEffects block " + String(block) + " is host float64")
        var words = List[Float64](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=count)
        slot[].nm_walk_words = words^
        slot[].imported[NLME_WALK_NM_WORDS] = True
    elif block >= MEMBER_BLOCK_FAMILY and block < MEMBER_BLOCK_FAMILY + NLME_FAMILY_BLOCKS:
        var k = block - MEMBER_BLOCK_FAMILY
        var i64 = _f64_at(k)
        var i32 = _f32_at(k)
        if i32 >= 0:
            if not empty and not call[].x.dense_host(MEMBER_F32):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: NonlinearMixedEffects block " + String(block) + " is host float32")
            var values = List[Float32](length=count, fill=Float32(0.0))
            if count > 0:
                unsafe_memcpy(dest=values.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
            slot[].f32[i32] = values^
            slot[].rows32[i32] = call[].x.rows
        else:
            if not empty and not call[].x.dense_host(MEMBER_F64):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: NonlinearMixedEffects block " + String(block) + " is host float64")
            var values = List[Float64](length=count, fill=0.0)
            if count > 0:
                unsafe_memcpy(dest=values.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=count)
            if i64 >= 0:
                slot[].f64[i64] = values^
                slot[].rows64[i64] = call[].x.rows
            elif k == NLME_BLOCK_MESSAGE:
                if count != 1:
                    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the NonlinearMixedEffects message block is one float64 code")
                slot[].message = values^
            else:
                slot[].phi = values^
        slot[].imported[k] = True
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a NonlinearMixedEffects member has no block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    for i in range(NLME_BLOCK_COUNT):  # small-loop(the blocks of a restore)
        var saem_block = (i == NLME_BLOCK_SAEM_COV or i == NLME_BLOCK_SAEM_SE or i == NLME_BLOCK_SAEM_MEAN
                          or i == NLME_BLOCK_SAEM_VAR or i == NLME_BLOCK_SAEM_HISTORY)
        # (leftovers3: the from_nmtran blocks are optional: a state not made from a control stream has none)
        var nm_block = i == NLME_WALK_NM_STREAM or i == NLME_WALK_NM_WORDS
        if not slot[].imported[i] and not (saem_block and not slot[].saem) and not nm_block:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted NonlinearMixedEffects state needs all " + String(NLME_BLOCK_COUNT)
                        + " blocks (block index " + String(i) + " is missing)")
    if len(slot[].nm_walk_bytes) > 0:
        # leftovers3: a loaded from_nmtran state answers nm_*, nmtran_spec_ and to_nmtran as the saved one did
        _nm_walk_unpack(slot, _nul_texts(Int(slot[].nm_walk_bytes.unsafe_ptr()), len(slot[].nm_walk_bytes)),
                        slot[].nm_walk_words)
    slot[].nm_walk_bytes = List[UInt8]()
    slot[].nm_walk_words = List[Float64]()
    slot[].imported = List[Bool]()
    slot[].fitted = True


# ---------------------------------------------------------------- the entry


def _nlme_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            # a prediction's ID and TIME are read from a slot of the device (lane w839; nlme/records_device.mojo)
            if member_handoff_route(call[].route):
                # ... and its answer left in one (audit w1041a; nlme/device_backend.mojo `predicted`); and a fit's ID and
                # TIME, and its DV beside them (lane w1180c: the state keeps copies of its own, `_kept_of`)
                return (_CAPABILITIES | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT | MEMBER_DEVICE_X_FIT
                        | MEMBER_DEVICE_Y_FIT)
        return _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        if call[].param_count < NW_WORDS or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a NonlinearMixedEffects member takes at least " + String(NW_WORDS) + " words")
        var given = _F64P(unsafe_from_address=call[].params)
        var words = List[Float64](length=call[].param_count, fill=0.0)
        for i in range(call[].param_count):  # small-loop(the NEW words: 220 and the refusal texts)
            words[i] = given[unsafe_offset=i]
        # lane lack-b3: a state made by from_nmtran keeps its control stream (texts 2 .. 4 after the fixed words,
        # nlme/nmtran_values.mojo); decoded once here, never per call
        var text = nmtran_words_text(words, 2)
        var base = nmtran_words_text(words, 3)
        var spec = List[UInt8]()
        if text.byte_length() > 0:
            _nul_ended(spec, nmtran_words_text(words, 4))
        call[].state = _mint(words^)
        if text.byte_length() > 0:
            var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
            slot[].nm_text = text^
            slot[].nm_base = base^
            swap(slot[].nm_spec, spec)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        if (call[].flags & MEMBER_FAMILY_QUERY) != 0 and call[].block == NLME_QUERY_SIMULATE:
            # lane fix-trees-meta (smoke 2afcec3334: "NonlinearMixedEffects.simulate's output is not sized by the
            # core"): the query asked as itself (core/member_host_door.mojo `member_host_call_result`) with its option
            # words is sized here as `_run_simulate` writes it: float32 r x n, r = n_replicates (option word 1; None
            # or 0: one), n the records (X's rows). Once per sizing
            var reps = Int(_option(call, 1, 0.0))
            call[].dst.rows = reps if reps >= 1 else 1
            call[].out_cols = call[].x.rows
            call[].classes = 0
            call[].out_dtype = MEMBER_F32
            return 0
        if call[].flags != MEMBER_OP_PREDICT:
            member_unsupported("NonlinearMixedEffects", call[].flags)
        call[].out_cols = 1
        call[].classes = 0
        call[].out_dtype = MEMBER_F32
        return 0
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _column_fit(slot, call)
    elif operation == MEMBER_OP_PREDICT and (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        _column_predict(slot, call)
    elif operation == MEMBER_OP_PREDICT and call[].block == NLME_QUERY_SIMULATE:
        _column_simulate(slot, call)
    elif operation == MEMBER_OP_PREDICT and call[].block == NLME_QUERY_TO_NMTRAN:
        _to_nmtran(slot, call)  # lane lack-b3: its answer is export block + 37, copied by the core into the RESULT
    elif operation == MEMBER_OP_EXPORT and call[].block == MEMBER_BLOCK_NOTICES and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # lane w802: FIT NOTICES by name (never in the index walk): the words after the covariance message's code
        # (nlme/fit_entry.mojo `_pack`); none before a fit, after a load, or for a fit that has none
        var noted = len(slot[].message) - 1 if len(slot[].message) > 1 else 0
        call[].dst = MemberMatrix(Int(slot[].message.unsafe_ptr()) + 8, noted // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported("NonlinearMixedEffects", operation)
    return 0


def nlme_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                   result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the NLME family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        # a prediction's X that is a slot of the device (lane w839), or a fit's with its y (lane w1180c): the operation
        # finds THE FOLD X WORD in `x.data` and `y.data`, and the kernel that builds the records tests ID, TIME and DV in
        # their own words; one compare or two for any other call
        var call = member_call_at(address)
        var handed = MemberHanded(call, operation, "NonlinearMixedEffects", fits=True)
        var left = MemberHandedDst(call, operation)  # (one compare for a host dst)
        var word = 0
        try:
            if left.given:
                left.refuse("NonlinearMixedEffects", False, (call[].flags & MEMBER_FAMILY_QUERY) != 0)
                if call[].x.data < 0:
                    left.open_slot(call)
                else:  # host records are put in time order, and their answers back in input order, on the host
                    left.open_host(call)
            word = _nlme_member(operation, address)
            left.keep(call)
        finally:
            left.close(call)
            handed.close(call)
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # has its lock, the unit entries (nlme/unit_kx_*.mojo, unit_base_host.mojo) are API tables published once,
            # the thread arenas are sized per launch, the contexts are used under the device-work lock; no other state
            # is reached. So its C calls take no process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
