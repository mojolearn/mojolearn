# SPDX-License-Identifier: Apache-2.0
"""THE CORE VERIFY'S WORDS AND RECORDS (lane CORE-VERIFY, 2026-12-06): the constants the C header mirrors
(capi/mojolearn_core.h MOJOLEARN_VERIFY_*, checked by tools/ops/check_capi_header.py) and the records of the generated
table core/verify_table.mojo (tools/ops/gen_verify_table.py), read by core/core_verify.mojo. No state, no Python.
"""
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
)

#: `mojolearn_verify_run`'s lane word for every lane
comptime VERIFY_ALL = -1
#: a flag of `mojolearn_verify_run`: the lane's first input word is changed by one unit in its last place (its raw
#: little-endian word + 1: one ULP of a float, one of an integer) and the lane is expected to report DIFFERS
comptime VERIFY_FLAG_TAMPER = 1
#: a lane's kind
comptime VERIFY_KIND_ESTIMATOR = 0
comptime VERIFY_KIND_FUNCTION = 1
#: A LANE'S CPU ROUTE (VerifyLane.cpu_route; tools/ops/gen_verify_table.py CPU_ROUTE_*: the same numbers)
comptime VERIFY_CPU_ROUTE_NONE = 0     # the lane's states are made on the library's own column
comptime VERIFY_CPU_ROUTE_FORWARD = 1  # it makes a state with device='cpu': a GPU library forwards it to the CPU's
comptime VERIFY_CPU_ROUTE_REPEAT = 2   # as FORWARD, and on the CPU column it would only repeat its same_as twin
#: a lane's outcome
comptime VERIFY_OUTCOME_MATCHED = 0        # its digest equals the recorded reference
comptime VERIFY_OUTCOME_DIFFERS = 1        # its digest differs from the recorded reference (a FAIL)
comptime VERIFY_OUTCOME_OWED = 2           # no reference recorded yet: never a pass (its digest is reported)
comptime VERIFY_OUTCOME_REFUSED = 3        # the lane did not run to a digest: its refusal in `text` (a FAIL)
# (lane w1043: or the lane runs a Program on device arrays, which no caller of the CPU library or of Metal can lend)
comptime VERIFY_OUTCOME_NOT_ON_COLUMN = 4  # the estimator / function has kernels on a GPU column only, and this is the CPU
# lane core-verify-commands (2026-12-07; the old `identity --repeats` / `verify --repeats`, `verify --smoke`'s "the same
# bits both times"): two runs of the lane on this column gave two digests (a FAIL: the lane moves on this box); its
# `digest` the first run's, its text the second's. Never written by a run of one repeat.
comptime VERIFY_OUTCOME_UNSTABLE = 5
#: the outcome words, in VERIFY_OUTCOME_* order (the evidence document's and the old commands' verdict words)
comptime VERIFY_OUTCOME_WORDS = "MATCHED\nDIFFERS\nOWED\nREFUSED\nNOT_ON_COLUMN\nUNSTABLE"
#: A LANE'S ANSWER (2026-12-14, Andrew: "imagine every vendor returning exactly the same incorrect answer"): beside its
#: digest outcome, the same fit's outputs judged against the expectations its conformance case states (VerifyLane
#: expect_*; core/verify_run.mojo `_answer_check`). A lane whose answer is WRONG fails even when its digest MATCHES.
comptime VERIFY_ANSWER_NONE = 0      # the lane states no expectation: digest only (listed in core/verify_expectations.tsv)
comptime VERIFY_ANSWER_CORRECT = 1   # every expectation it states holds
comptime VERIFY_ANSWER_WRONG = 2     # an expectation does not hold (a FAIL): the first one's words in `answer_text`
comptime VERIFY_ANSWER_UNJUDGED = 3  # it states expectations and this run did not judge them (an input tamper, a lane
                                     # that did not reach its outputs, a lane not on this column)
#: the answer words, in VERIFY_ANSWER_* order (the evidence document's words)
comptime VERIFY_ANSWER_WORDS = "NONE\nCORRECT\nWRONG\nUNJUDGED"
#: a flag of `mojolearn_verify_run`: THE ANSWER TAMPER. No input moves; each lane's FIRST expectation moves (a value
#: past its tolerance, a text by one byte, a dtype or an extent to another), so every lane that states an expectation
#: is expected to report its answer WRONG while its digest still MATCHES (capi/tests/smoke_verify.h runs it)
comptime VERIFY_FLAG_TAMPER_ANSWER = 4
#: an expectation's form (VerifyLane.expect_forms: bits; core/verify_run.mojo `_answer_check`)
comptime VERIFY_EXPECT_VALUES = 1    # the field's float64 elements: as many as stated, each within the tolerance (0: the
                                     # same float64 bits; a NaN matches any NaN; an infinity only itself)
comptime VERIFY_EXPECT_LEADING = 2   # the old oracle's form (name ""): the digested call's first numeric field's leading
                                     # elements, each equal or within the tolerance (a NaN never)
comptime VERIFY_EXPECT_TEXT = 4      # a TEXT field's exact value (its bytes up to the first NUL)
comptime VERIFY_EXPECT_CONTAINS = 8  # a TEXT field holding the text (its NULs read as newlines)
comptime VERIFY_EXPECT_DTYPE = 16    # the field's MOJOLEARN_DTYPE_* (a visible scalar's is never judged: it is read as
                                     # float64, as capi/tests/function_smoke.c reads it)
comptime VERIFY_EXPECT_SHAPE = 32    # the field's rank and extents (an extent stated -1: any, a member case's
                                     # "shape_any")
#: the member cases' checks a joined estimator lane carries (capi/tests/member_cases_run.h `mc_expect`, the same rule):
#: every element finite; every element in [lo, hi] (its two stated values); each row's sum within the tolerance of the
#: one stated value (a rank-2 field's rows, else the whole field one row); every element within the tolerance of one of
#: the stated values. An entry of no form bit is the member cases' "answered": the output exists by name.
comptime VERIFY_EXPECT_FINITE = 64
comptime VERIFY_EXPECT_RANGE = 128
comptime VERIFY_EXPECT_ROWS_SUM = 256
comptime VERIFY_EXPECT_IN_SET = 512
#: the call answers NO output of the entry's name (neither a visible scalar nor a RESULT field): an output the schema
#: leaves out for the settings the test passes (its `when`). The answer tamper flips it: the moved entry states the
#: output present, so a right answer reads wrong
comptime VERIFY_EXPECT_ABSENT = 1024
#: lane w701b: every column of a rank-2 field holds exactly the one stated count of zeros (torch.nn.init.sparse_: the
#: rule fixes how many, a random stream which); any other element is a number other than 0
comptime VERIFY_EXPECT_COLUMN_ZEROS = 2048
#: audit w749a (AGENTS.md "A result can say which solver ran and where, so a verify test reads it"): AN ENTRY OF ONE
#: COLUMN. The entry is judged only by the CPU library (ON_CPU) or only by a GPU library (ON_GPU); the other column
#: skips it (core/verify_run.mojo `_entry_here`, a compile-time word of the library). It is how a test states "this
#: notice is present on a GPU and absent on the CPU" (a part a GPU library computed on the CPU says so:
#: core/host_ran.mojo), the one expectation that may differ between columns: the notice says where the work ran. A
#: case's "column": "cpu" | "gpu" (tools/ops/gen_verify_table.py `member_entries`, `expectation_lines`), which the C
#: runner of the member cases already reads. Bits beside the form's own; nothing of them enters a digest.
comptime VERIFY_EXPECT_ON_CPU = 4096
comptime VERIFY_EXPECT_ON_GPU = 8192
#: lane w930a: AN ENTRY OF THE APPLE GPU LIBRARY, or of every library but it ("column": "metal" | "not_metal"). A Session's
#: record of its transfers is the one answer that differs there: a Metal context copies no buffer of another, so an
#: estimator's X comes to the host once where NVIDIA and AMD lend it. A test that states such a record leaves the text out
#: of its digest ("skip_fields"): the digest is one for every column
comptime VERIFY_EXPECT_ON_METAL = 65536
comptime VERIFY_EXPECT_OFF_METAL = 131072
#: lane w801: a rank-2 field V holds eigenvectors in its columns, for a problem that does not fix them (a repeated
#: eigenvalue has a plane of them): every word of A V - V diag(w) and of V^H V - I is within the tolerance of 0. The
#: stated values: w's n numbers, then the n x n words of A, row major, as (re, im) pairs for a complex field
comptime VERIFY_EXPECT_EIGENVECTORS = 16384
#: lane w863: a TEXT field that is one of a stated closed set (the entry's text: the set's texts joined by '|'; one that
#: ends in '*' is a beginning): what can be judged of an answer that names the library's own column (its vendor, its
#: GPU architecture), with ON_CPU / ON_GPU beside it
comptime VERIFY_EXPECT_TEXT_IN = 32768
#: lane w1035: a RELATION the output holds where no single value can be stated (a random split's sides are every row once,
#: a clustering is known up to its clusters' numbers): the entry's text is the relation's word, then the other outputs,
#: the statistic or the width it names, '|' between; its values are the relation's numbers. The closed set of words and what each means:
#: tools/ops/verify_relations.py; core/verify_run.mojo `_relation_check` holds them
comptime VERIFY_EXPECT_RELATION = 262144
#: lane w1035: a TEXT field that is the SHA-256, 64 lower-case hex digits, of the scratch file the entry's text names
#: ("{verify_dir}/<file>", one a call of this test wrote): the one value a checkpoint's digest can be held to
comptime VERIFY_EXPECT_FILE_SHA256 = 524288
#: lane w1035: beside VERIFY_EXPECT_TEXT or _CONTAINS: the entry judges the text of the scratch file its NAME gives, not an
#: output of the call: what a writer that answers nothing wrote (datasets.dump_svmlight_file)
comptime VERIFY_EXPECT_FILE = 1048576
#: VerifyLane.expect_calls' word of an entry that judges a FITTED ATTRIBUTE of the lane's state (a fit-only lane: its
#: digest is the fitted state; since audit w748a also a multi-call lane, read after its last call): the entry's name
#: is the attribute, its shape is compared with the attribute's run-time
#: shape read through mojolearn_estimator_attribute_shape_n (core/verify_run.mojo `_attributes_judge`); -1 is the
#: lane's one judged call, k >= 0 call k of a multi-call lane
comptime VERIFY_CALL_ATTRIBUTES = -2
#: audit w684a (2026-12-23): VerifyLane.expect_calls' word of an entry that judges AFTER CALL k of a function lane's
#: state field (VerifyLane.after, run on the state the function answered: check_cv's splitter): VERIFY_CALL_AFTER - k.
#: core/verify_run.mojo `_after_expectations` hands those entries to the after calls' run, judged on each call's kept
#: RESULT fields as a multi-call lane's are (`_calls_digest`); the function's own call skips them (`_answer_check`)
comptime VERIFY_CALL_AFTER = -16
#: lane core-verify-commands: the most a selected run repeats each lane (the old `--repeats`; two already catch a lane
#: that moves on this box)
comptime VERIFY_REPEATS_MAX = 8

#: how a lane's fixture is handed to its fit (tools/ops/gen_member_schema.py FIT_FORMS; capi/tests/conformance_load.h
#: MOJOLEARN_CONFORMANCE_FIT_*; capi/tests/capi_smoke.c `case_fit_of` reads the same words)
comptime VERIFY_FIT_XY = 0
comptime VERIFY_FIT_Y_ONLY = 1
comptime VERIFY_FIT_LABEL_COUNTS = 2
comptime VERIFY_FIT_Y_COLUMN = 3
comptime VERIFY_FIT_Y_PAIRS = 4
comptime VERIFY_FIT_EPOCHS = 5

#: what a lane's CALL reads of its fixture (lane VERIFY-COVER; tools/ops/gen_verify_table.py CALL_INPUTS): nothing (an
#: X-less method: a random stream's draws), X, or X and the float y (a stratified splitter's labels)
comptime VERIFY_INPUT_NONE = 0
comptime VERIFY_INPUT_X = 1
comptime VERIFY_INPUT_XY = 2


struct VerifyRef(Copyable, Movable):
    """One ESTIMATOR / ESTIMATOR_LIST value of a lane's construction (lane VERIFY-COVER): parameter `param` names the
    states made earlier by the lane (`makes`: their indexes in `VerifyLane.makes`, in order), one handle (`is_list`
    False) or a list of them (`names` the (name, estimator) pairs' names; empty: an unnamed list). Resolved into the
    value the C library decodes from MOJOLEARN_VALUE_ESTIMATOR / _LIST (core/core_verify.mojo `_ref_value`)."""
    var param: String
    var is_list: Bool
    var makes: List[Int]
    var names: List[String]

    def __init__(out self, var param: String, is_list: Bool, var makes: List[Int], var names: List[String]):
        self.param = param^
        self.is_list = is_list
        self.makes = makes^
        self.names = names^


struct VerifyMake(Copyable, Movable):
    """A state a lane makes BEFORE its own (lane VERIFY-COVER): a nested estimator of a meta-estimator, a
    specification handed to the estimator that reads it (a GP kernel to GaussianProcessRegressor, a family to GEE, a
    model to a sampler): made by name with its values and its own references to earlier makes."""
    var estimator: String
    var keys: List[String]
    var values: List[SchemaValue]
    var refs: List[VerifyRef]
    # interface version 13 (lane wire-core; contract A6; lane P1b V1 / p1b2, lane P1a W3): the make is FITTED before
    # the states that reference it are made (a holder's or a function's estimator must be fitted: the retired parallel query holder,
    # the retired reference-sharded k-NN holder, the retired distributed IVF holder, the retired forest predictor holder, the prediction functions of the
    # parallel modules): on its own `fit_arrays` when given, else an estimator lane's make on the lane's fixture (as
    # the C smoke fits a conformance case) and a function lane's on its arrays "X" and "y"; False: made only
    var fit: Bool
    # its own fit arrays ("X", "y": the estimator-case form's `prefit`); none: as `fit` says
    var fit_arrays: List[VerifyArray]
    # contract B7 (lane wire-gen's spelling, taken by lane wire-core2): THE FILL (lane NN3): right after NEW, method
    # `fill_method` is called with its declared array block filled by rule `fill_rule` (VERIFY_FILL_NN3_RAMP) over the
    # shapes its schema states (SchemaArray.shape), their symbols' values `fill_keys` / `fill_values`; "" none
    var fill_method: String
    var fill_rule: Int
    var fill_keys: List[String]
    var fill_values: List[Int]
    # contract B7: the make is NOT a construction by name but the STATE OUTPUT of calling `on_method` (with this make's
    # `keys` / `values`) on make `on_make` (-1: a construction by name)
    var on_make: Int
    var on_method: String
    # lm1b W-V2 (leftovers2): the make is the STATE OUTPUT of calling FUNCTION `on_function` (lm_corpus.prepare's
    # TokenizedCorpus) with this make's `keys` / `values` (a "{verify_dir}" text a scratch file) and `refs`; "" none
    var on_function: String
    # audit w1073a: a nested search's param_grid entries, as `VerifyLane.grid`, and the explicit folds of its cv (each
    # fold's training rows, then its test rows), both given right after NEW; empty: none
    var grid: List[VerifyGrid]
    var folds: List[VerifySide]

    def __init__(out self, var estimator: String):
        self.grid = List[VerifyGrid]()
        self.folds = List[VerifySide]()
        self.estimator = estimator^
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.refs = List[VerifyRef]()
        self.fit = False
        self.fit_arrays = List[VerifyArray]()
        self.fill_method = String("")
        self.fill_rule = 0
        self.fill_keys = List[String]()
        self.fill_values = List[Int]()
        self.on_make = -1
        self.on_method = String("")
        self.on_function = String("")


struct VerifySide(Copyable, Movable):
    """One side of an explicit fold of a make's cv: its row numbers. A record of its own: a packed field holds a scalar, a
    record or a list of one of them, never a list of lists (tools/ops/packed_rows.py `Layout`)."""
    var rows: List[Int64]

    def __init__(out self):
        self.rows = List[Int64]()


struct VerifyGrid(Copyable, Movable):
    """One param_grid / param_distributions entry of a lane's search (lane VERIFY-COVER): dict `which` (its index in a
    list of dicts), key `key`, its candidate values; given to the state as mojolearn_estimator_grid gives it
    (core/member_host_door.mojo `member_host_grid`) before the fit or the call."""
    var which: Int
    var key: String
    var values: List[SchemaValue]

    def __init__(out self, which: Int, var key: String):
        self.which = which
        self.key = key^
        self.values = List[SchemaValue]()


struct VerifyArray(Copyable, Movable):
    """One array argument of a function lane: `key`, its dtype (MEMBER_* / RESULT_DTYPE_TEXT), its extents (`shape`:
    the rank is its length, as the C function smoke ranks it) and its little-endian row-major bytes (TEXT: the values,
    each NUL-ended)."""
    var key: String
    var dtype: Int
    var shape: List[Int64]
    var bytes: List[UInt8]

    def __init__(out self, var key: String, dtype: Int, var shape: List[Int64], var bytes: List[UInt8]):
        self.key = key^
        self.dtype = dtype
        self.shape = shape^
        self.bytes = bytes^


#: A VerifyArray of a call filled by lane NN3's ramp over its shape (contract A6): element k of array j is
#: ((k * 37 + j * 11) % 17 - 8) / 256, + 1 for array 0; float32.
comptime VERIFY_FILL_RAMP = -7
#: contract B7 (lane wire-gen's tools/ops/gen_verify_table.py FILL_RULES): VerifyMake / VerifyLane `fill_rule` 1, the
#: same ramp over each declared array of `fill_method`, shaped by its schema shape over the fill words
comptime VERIFY_FILL_NN3_RAMP = 1
#: VerifyCall.on: the lane's own state; k >= 0 make k (contract B7, the generator's spelling; lane wire-core2: was
#: -2 - k, with k >= 0 a state an earlier call made, which B7 writes as a make's `on_make` instead).
comptime VERIFY_ON_LANE = -1
#: lane fault-arms (2026-12-09; the old batch_source.py:ops-batch-source-resume): a call's VerifyRef whose `makes` holds
#: this index names THE LANE'S OWN STATE (the generator's {"key", "ref": "lane"}): a BatchSource lane's shard source
#: handed to Program.fit(source=), Program.save_training(source=) and Session.load_training(source=) of a make's
#: session (core/verify_run.mojo `_ref_value`). Never a make's index (those are >= 0).
comptime VERIFY_REF_LANE = -1
#: lane leftovers3: in a loopback peer's TEXT values (VerifyLane.peer), the port the lane's listening call bound; lane
#: w1031: in the TEXT values of a lane's calls, the port its listening peer bound (VerifyLane.peer_listens)
comptime VERIFY_PORT_MARK = "{verify_port}"
#: lane verify-in-core round 2 (sub-lane P): a VerifyArray of a call that is AN EARLIER CALL'S OUTPUT (its dtype word):
#: its bytes are taken at run time from the RESULT field VerifyCall.array_ref_fields names of the call (product)
#: VerifyCall.array_ref_calls names, in the order of the call's ref arrays (state_dict -> load_state_dict, encode ->
#: decode, sync_state -> load_state); a field "*" stands for every field of that RESULT, in order, each one array
comptime VERIFY_ARRAY_REF = -8
#: lane verify-in-core round 3 (sub-lane P3; the old decomp.py:x-decomp-pca-csr and m_transform.py:umap-supplied-graph):
#: a VerifyArray that is a SPARSE CSR matrix (its dtype word). `shape` is [rows, cols]; `bytes` hold, little-endian,
#: three int64 words [nnz, the values' MEMBER dtype (F32 / F64), the indices' and pointers' MEMBER dtype (I32 / I64)],
#: then the nnz values, the nnz column indices and the rows + 1 row pointers. The core hands it as the C caller hands a
#: CSR (capi/mojolearn_core.h `mojolearn_sparse`: a twelve-word descriptor over these bytes, its dtype word
#: MEMBER_LAYOUT_SPARSE; core/core_verify.mojo `_csr_words`); the tamper moves its first normal value
comptime VERIFY_ARRAY_CSR = -9
#: lane w484a: a VERIFY_ARRAY_CSR array (the same bytes and shape) handed in the PARTS form Python and Julia send
#: (MOJOLEARN_SPARSE_STRIDED_PARTS: the descriptor's data, indices and pointers each a rank-1 `mojolearn_strided`
#: descriptor over these bytes; core/sparse_strided_parts.mojo). Only a fit-output lane's declared keyword array
#: (core/verify_run.mojo `_declared_block`; tools/ops/gen_member_schema.py allows "parts" there alone)
comptime VERIFY_ARRAY_CSR_PARTS = -10
#: the three header words of a VERIFY_ARRAY_CSR array's bytes
comptime VERIFY_CSR_HEAD = 24
#: audit w683a (task L3 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md: the DLPack entry judged on every
#: column): a function lane's dense array handed THROUGH DLPACK, as a framework's host tensor arrives (a kDLCPU
#: DLManagedTensor given to mojolearn_function_call in the direct form, its address with MOJOLEARN_LAYOUT_DLPACK, and
#: described by the call's entry, capi `dlpack_lower_block`; lane w691, was described first through the deleted
#: mojolearn_dlpack_describe; core/verify_run.mojo `_dlpack_in`). `shape` its extents; `bytes` hold one little-endian
#: int64 word, the elements' MEMBER dtype, then the row-major elements; the tensor's data is the bytes' address and its byte_offset
#: VERIFY_DLPACK_HEAD, so a reader that drops the byte offset reads the header as the first element (the fault arm
#: coverage-dlpack-byte-offset-dropped). The generator's "dlpack": true (tools/ops/gen_verify_table.py `array_line`)
comptime VERIFY_ARRAY_DLPACK = -11
#: the header word of a VERIFY_ARRAY_DLPACK array's bytes (the DLPack byte_offset of its elements)
comptime VERIFY_DLPACK_HEAD = 8
#: lane w701: or-ed into that header word, the tensor is handed as a DLPack 1.0 one its producer marked READ_ONLY (the
#: generator's "dlpack": "read_only"): read as any array, refused where the call writes it in place
comptime VERIFY_DLPACK_READ_ONLY = 256
#: lane w703a: a method call's float32 vector handed ON THE DEVICE, as a framework's gradient on the GPU arrives: the
#: verify copies the lane's words into a device vector of its own (core/seam_verify.mojo `seam_verify_lend`) and gives the
#: call its DLPack tensor (kDLCUDA / kDLROCM; core/verify_run.mojo `_lend_in`). `shape` [n]; `bytes` the n float32 words,
#: no header. The CPU library and Metal, whose arrays no C caller can lend, take the same words as a host array, so the
#: lane's answer is one on every column. The generator's "device": true (tools/ops/gen_verify_table.py `array_line`)
comptime VERIFY_ARRAY_DEVICE = -12
#: lane w1043: AN ARRAY OF A PROGRAM'S RUN ON THE DEVICE (docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, "EXACTLY
#: WHAT L5 ADDS FOR THE DEVICE RUN"): lent as VERIFY_ARRAY_DEVICE's is, and never handed as a host array instead: the test is
#: of the device run, so the CPU library and Metal, where no caller can lend one, answer NOT_ON_COLUMN
#: (core/verify_run.mojo `_program_device_absent`). The four words say how it comes to hold its float32 words:
#:   _INPUT   copied from the host and synchronized
#:   _KERNEL  written by a kernel on the library's own stream, then synchronized (the caller gives the run no stream)
#:   _STREAM  written by a kernel on a SECOND stream, behind a delay and never synchronized: that stream's handle is the
#:            run's `stream`. One such array a call
#:   _OUTPUT  the caller's own output array (MOJOLEARN_ARRAY_INOUT), after the inputs, one per program output: `bytes` what it
#:            holds before the run; it is read back as the RESULT field "output<k>", never tampered
#: The generator's "device": "input" | "kernel" | "stream" | "output" (tools/ops/gen_verify_table.py PROGRAM_DEVICE)
comptime VERIFY_ARRAY_PROGRAM_INPUT = -13
comptime VERIFY_ARRAY_PROGRAM_KERNEL = -14
comptime VERIFY_ARRAY_PROGRAM_STREAM = -15
comptime VERIFY_ARRAY_PROGRAM_OUTPUT = -16
#: lane w1452: a caller's device array (as VERIFY_ARRAY_DEVICE) that the call must READ WHERE IT LIES: float32, or int32 labels.
#: A call given one that moves any block between the host and the device (core/resident_upload_count.mojo
#: `handoff_crossings`), or answers an array in host memory, is refused in the test's words; its digest cannot show
#: either, since a copy holds the same numbers. The generator's "device": "in_place"
comptime VERIFY_ARRAY_IN_PLACE = -17
comptime VERIFY_ARRAY_IN_PLACE_I32 = -18
#: lane verify-in-core round 3 (sub-lane P3; the old verify's `--show-paths`, `paths_sample`, `_verify_paths.py`): a flag
#: of a verify run (core/core_verify.mojo `verify_outcomes`): every selected lane runs on the calling thread between
#: activity_begin and activity_end (core/launch_log.mojo: the process-wide activity record of GPU launches, uploads,
#: downloads and host tasks) and its outcome keeps that record as JSON (VerifyOutcome.activity), so each side's work per
#: lane is on the report. Never set by a plain run: no lane pays for it. Not a header word (no adapter names it yet).
comptime VERIFY_FLAG_ACTIVITY = 2
#: audit verify-parts (2026-12-09): EVERY flag a verify run knows, the one set its admission tests (core/core_verify.mojo
#: `verify_outcomes`): any other bit, or a negative word, is refused in words. A new flag is added here and nowhere else.
#: The first unused bit (the C smoke's unknown flag, capi/tests/smoke_verify.h) is the next power of two above it.
comptime VERIFY_FLAGS_KNOWN = VERIFY_FLAG_TAMPER | VERIFY_FLAG_ACTIVITY | VERIFY_FLAG_TAMPER_ANSWER


struct VerifyCall(Copyable, Movable):
    """ONE CALL of THE MULTI-CALL FORM (interface version 13; contract B7, lane wire-gen's spelling taken by lane
    wire-core2; lane NN1's W9, lane NN3's conformance_verify keys written in it by the generator): `method` (a method
    name of the state `on` names: -1 the lane's, k make k), its values (`keys` / `values`; `refs` a value that is a
    made state, as a construction's; `ref_keys[i]` a value that is call `ref_calls[i]`'s output: the tensor id or
    state handle it produced, as an INT value), its array block (`arrays`, in the method's declared order; dtype
    VERIFY_FILL_RAMP: filled by the ramp rule over its shape), and `digest`: this call's outputs (or the state it made)
    are the lane's digest (VerifyLane.digest_call names the same call). The method "set_params" (audit w707a) is no
    member method: its values go through mojolearn_estimator_set_params (core/verify_run.mojo `_run_lane_call`)."""
    var method: String
    var on: Int
    var keys: List[String]
    var values: List[SchemaValue]
    var refs: List[VerifyRef]
    var ref_keys: List[String]
    var ref_calls: List[Int]
    var arrays: List[VerifyArray]
    var digest: Bool
    # lane nn1b (W9 follow-up): >= 0: the call runs on the STATE call `on_call` made (a captured Program's run, a
    # loaded Program's save); -1: `on` says the target. A state product passed by `ref_calls` is an ESTIMATOR value.
    var on_call: Int
    # (leftovers3: genfix2's `before_make` removed: the corpus lanes take VerifyLane.file_names; core/core_verify.mojo)
    # lane core-verify-commands: THE TAMPER'S CALL: when one call of a lane says so, VERIFY_FLAG_TAMPER changes the first
    # float32 word of THAT call's arrays (a run's input, a fit's targets) and of no earlier call's (a captured program's
    # placeholder, whose value no output reads); False for every call of every other lane (the first array given).
    # Written by the generator from a call's "tamper": true (WIRING W-VC2). Lane verify-in-core round 2 (sub-lane P): a
    # marked call with no float32 array moves the first word of its first numeric array of any dtype (an int32 token
    # id + bump: a language model's train_step / logits on ids alone); a float32 array is still preferred.
    var tamper: Bool
    # lane parity-large-c (G16, the verify-graph control-checkpoint cases): MORE PRODUCTS of this call, each kept after
    # its own product as one more entry of the run's product list (core/core_verify.mojo `_run_lane_call`, `_pick`):
    # "made:<k>" the k-th state the call made (Session.load_control's condition 1 and otherwise 2), "field:<name>" the
    # first integer word of its RESULT field <name> (load_control's restored optimizer id; 0 when absent). Later calls'
    # `ref_calls` / `on_call` index that product list (equal to the call index while no call keeps picks). Written by
    # the generator from a call's "also" (WIRING, tools/ops/gen_verify_table.py).
    var keep_picks: List[String]
    # lane verify-in-core round 2 (sub-lane P): THE ARRAY REFS. Each array of `arrays` whose dtype is VERIFY_ARRAY_REF
    # is, in order, the RESULT field `array_ref_fields[i]` ("*": every field, in order) of the earlier call whose
    # product index is `array_ref_calls[i]`; `keep_result` marks a call whose RESULT a later call's ref reads (its
    # fields kept by the run, core/core_verify.mojo `_run_lane_call`); `keep_inout` keeps the call's INOUT arrays as they
    # were left (zero_grad's buffer) as RESULT fields named by the declared array. Written by the generator from a call
    # array {"key", "ref": "$name", "field"} and a call's "inout": true. Empty / False for every other call.
    var array_ref_calls: List[Int]
    var array_ref_fields: List[String]
    var keep_result: Bool
    var keep_inout: Bool
    # lane verify-in-core round 3 (sub-lane P3): THE FUNCTION CALL. Non-empty: this call is not a method of a state but
    # the public FUNCTION of this path (lowbit.pack / lowbit.unpack between a block's calls, set_numeric_profile around a
    # call), run as a function lane's call runs it (core/function_route.mojo `function_run`) with this call's values,
    # its references (made states, earlier products) and its arrays (ref arrays resolved; a ramp array filled); its
    # RESULT is the call's kept fields (a later ref array reads them), its product its STATE output (negated, as a
    # state's) or its RESULT's first int64 word. Written by the generator from a call's "function".
    var function: String
    # lane verify-in-core round 3 (sub-lane P3): THE MAKE CALL. Non-empty: this call CONSTRUCTS schema estimator `make`
    # by name (core/core_verify.mojo `_made`) with this call's values, its references to makes and to EARLIER CALLS'
    # products (a Program a call built and saved, a load-training state, a ParamGroup over tensors the lane's calls
    # made), after the calls before it: the make a lane's `makes` cannot give (makes are made before every call). Its
    # product is the made state (negated); the lane frees it. Written by the generator from a call's "make".
    var make: String
    # lane verify-in-core round 3: a MAKE call's FIT: non-empty, the made state is fitted right after its construction
    # through this FIT method of its class on the lane's fixture (`_fixture_fit` with that method's inputs: an MCMC's
    # run reads none, a ParticleFilter's filter one feature), as a lane's make with "fit" is. Written from "fit".
    var make_fit: String
    # lane fault-arms (2026-12-09; the load_optimizer_state round trip, the old tape_optimizer's load_optimizer_state):
    # THE JSON DICT VALUES. Value `json_dict_keys[d]` is a DICT built from the JSON object in TEXT field
    # `json_dict_fields[d]` of the RESULT of the earlier call whose product index is `json_dict_calls[d]` (kept by the
    # run: that call's `keep_result`): every NUMBER member as float64, read from its token (Session.optimizer_state's
    # step and bias-correction powers), except each member `json_remap_names[r]` (with `json_remap_of[r] == d`), which
    # takes the product of call `json_remap_calls[r]` instead (a buffer's tensor id in ANOTHER session: the moments
    # copied into a fresh session). A remap naming no member of the object refuses the call in words (core/verify_run.mojo
    # `_json_dict_values`). Written by the generator from a call value {"key", "json_dict": "$name", "field", "remap":
    # {member: "$name"}}. Empty for every other call (one len() per call).
    var json_dict_keys: List[String]
    var json_dict_calls: List[Int]
    var json_dict_fields: List[String]
    var json_remap_of: List[Int]
    var json_remap_names: List[String]
    var json_remap_calls: List[Int]
    # audit deleted-doors-audit (2026-12-09): THE CALLER'S NAMES. True: this call's array keys travel as the C caller's
    # NUL-ended names (MemberCall.array_keys) to a method whose arrays the caller names ("named": true, arrays_named:
    # ImportedProgram.run's inputs by name), as mojolearn_member_call_named passes them through; False (every other
    # call): an arrays_named method's block is given in the declared order with no keys, as before. Written by the
    # generator from a call's "named_arrays": true.
    var named_arrays: Bool
    # lane verify-cover2 (2026-12-10): THE SAVED STATES. Value `values[saved_values[i]]` (a "{verify_dir}" text) names a
    # scratch file the run writes first: the state `saved_of[i]` (VERIFY_ON_LANE the lane's own, k make k) saved by the
    # C library's save body (core/archive_member_entry.mojo `archive_model_save`, as a function lane's `saved_makes`),
    # so a named constructor that loads a model file the library saved (a checkpoint restore) reads it. Written by the
    # generator from a call value {"key", "saved": "lane" | "make:<k>"}. Empty for every other call (one len() per call).
    var saved_values: List[Int]
    var saved_of: List[Int]
    # lane onnx-ext (2026-12-11): THE LOAD CALL. Non-empty: this call is the C library's model load
    # (mojolearn_model_load_as's body, core/member_meta_archive.mojo `meta_model_load_as`) of the file at `load_path` (a
    # "{verify_dir}" text: a scratch file an earlier call wrote, exporters.onnx.write's ONNX file or a save's model
    # file) as class `load_as` ("" any class) on this library's column; its product is the loaded state (negated, as a
    # made state's), which later calls run on ("on": its "as") and the lane frees. Written by the generator from a
    # call's "load" and "class". Empty for every other call (one byte_length() per call).
    var load_path: String
    var load_as: String
    # lane w703e (2026-12-22): THE REFUSED CALL. Non-empty: this call must be refused in words that hold this text, and
    # the lane goes on: its later calls read the states as the refusal left them (a fit refused for its validation_data
    # leaves the model's parameters, so the next predict answers as before it). Not refused, or refused in other
    # words: the lane is refused, saying so. It makes no product, takes no tamper and is never digested (core/verify_run.mojo
    # `_lane_call`). A lane whose LAST word is the refusal is `VerifyLane.expect_refusal`'s. Written by the generator from
    # a call's "refusal". Empty for every other call (one byte_length() per call).
    var refusal: String
    # lane w1031 (2026-12-29): THE TEXT VALUES. Value `text_keys[t]` is the text the earlier call of product index
    # `text_calls[t]` answered in its TEXT field `text_fields[t]` (kept by the run: that call's `keep_result`), handed on
    # as a caller hands it (BatchSource.state_dict's JSON text to load_state_dict: it holds the shards' content digest,
    # which no table can state; core/verify_run.mojo `_text_values`). Written by the generator from a call value {"key",
    # "text_of": "$name", "field"}. Empty for every other call (one len() per call).
    var text_keys: List[String]
    var text_calls: List[Int]
    var text_fields: List[String]

    def __init__(out self, var method: String):
        self.method = method^
        self.on = VERIFY_ON_LANE
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.refs = List[VerifyRef]()
        self.ref_keys = List[String]()
        self.ref_calls = List[Int]()
        self.arrays = List[VerifyArray]()
        self.digest = False
        self.on_call = -1
        self.tamper = False
        self.keep_picks = List[String]()
        self.array_ref_calls = List[Int]()
        self.array_ref_fields = List[String]()
        self.keep_result = False
        self.keep_inout = False
        self.function = String("")  # lane verify-in-core round 3: "" a method call (every call before)
        self.make = String("")
        self.make_fit = String("")
        self.json_dict_keys = List[String]()  # lane fault-arms: none (every call before)
        self.json_dict_calls = List[Int]()
        self.json_dict_fields = List[String]()
        self.json_remap_of = List[Int]()
        self.json_remap_names = List[String]()
        self.json_remap_calls = List[Int]()
        self.named_arrays = False
        self.saved_values = List[Int]()  # lane verify-cover2: none (every call before)
        self.saved_of = List[Int]()
        self.load_path = String("")  # lane onnx-ext: "" not a load call (every call before)
        self.load_as = String("")
        self.refusal = String("")  # lane w703e: "" a call that is served (every call before)
        self.text_keys = List[String]()  # lane w1031: none (every call before)
        self.text_calls = List[Int]()
        self.text_fields = List[String]()


struct VerifyLane(Copyable, Movable):
    """One lane: its name (the estimator's class name, or the function's path), kind, recorded reference digest ("":
    OWED), whether its kernels exist on a GPU column only, and its inputs. An estimator lane: its fixture, fit form,
    whether a partial fit runs first, its construct values and fit keywords (the conformance case's). A function lane:
    its named values (`keys` / `values`) and its arrays.
    Lane VERIFY-COVER: an estimator lane may make, fit and digest ANOTHER schema estimator than its name (`estimator`:
    a specification's lane is the estimator that reads it, made with the specification's handle), make other states
    first (`makes`, handed over through `refs`), give a search its grid (`grid`), fit through a FIT method of another
    name (`fit_method`: ParticleFilter's filter; "" no fit: a splitter, a copula), and digest the outputs of one method
    call (`call_method`, its keywords and what it reads of the fixture) instead of the fitted state."""
    var name: String
    var kind: Int
    var expected: String
    var gpu_only: Bool
    var fixture: Int
    var fit_form: Int
    var before_fit: Bool
    var keys: List[String]
    var values: List[SchemaValue]
    var fit_keys: List[String]
    var fit_values: List[SchemaValue]
    var arrays: List[VerifyArray]
    var estimator: String       # "" the lane's name
    var fit_method: String
    var makes: List[VerifyMake]
    var refs: List[VerifyRef]
    var grid: List[VerifyGrid]
    var call_method: String
    var call_input: Int
    var call_keys: List[String]
    var call_values: List[SchemaValue]
    # interface version 13 (lane wire-core; contract A6): a FUNCTION lane's makes are handed to its params through
    # `refs` (misc-a W-VERIFY-1, P1a W3) and `digest_make` >= 0 digests make k after the call (a function that fits a
    # state in place) instead of the call's outputs; `calls` THE MULTI-CALL FORM (NN1 W9, NN3), run after the fit
    var digest_make: Int
    var calls: List[VerifyCall]
    # contract B7 (lane wire-gen's spelling, taken by lane wire-core2): `digest_call` >= 0 the lane's digest is call
    # k's output; `calls_first` (lane wire-gen2, nn2a W8) the calls BUILD the lane's state (Sequential's layer methods,
    # compile) BEFORE its fit and the digest is the fitted state's; a function lane's value that is call k's output
    # (`ref_keys` / `ref_calls`); the lane's own state's FILL (as VerifyMake's)
    var digest_call: Int
    var calls_first: Bool
    var ref_keys: List[String]
    var ref_calls: List[Int]
    var fill_method: String
    var fill_rule: Int
    var fill_keys: List[String]
    var fill_values: List[Int]
    # lane nn1b: the lane's own state is a BatchSource on the LIGHT batch-shard fixture: before it is made, the core
    # verify writes the fixture (core/verify_batch_shards.mojo; a tamper run writes it with one record one step
    # longer) into a directory of its own and gives that directory as the construction's `path`
    var shards: Bool
    # lane misc-a2 W-VERIFY-SKIP (wired by lane integ2): a function lane's RESULT fields left out of its digest (they
    # are not bits of the computation: cross_validate's fit_time / score_time are seconds); empty for every other lane
    var skip_fields: List[String]
    # lane misc-a2 W-VERIFY-SAVE (wired by lane integ2): value `saved_keys[i]` is the path of make `saved_makes[i]`
    # after its fit, saved by the core's own save body into the verify's scratch directory (core/verify_scratch.mojo)
    var saved_keys: List[String]
    var saved_makes: List[Int]
    # lane leftovers3 (Worker's lane): THE LOOPBACK PEER. `peer` holds one make (none for every other lane): the state
    # made in a SECOND host task once the lane's digested call (a Coordinator's run on the lane's state) listens, its
    # TEXT values' VERIFY_PORT_MARK replaced by the port that run bound; its method `peer_method` (a Worker's run) is
    # called and the state freed, while the digested call runs on the other task (core/core_verify.mojo
    # `_run_with_peer`). The peer's construction may name the lane's makes (`refs`), never a state a call made.
    var peer: List[VerifyMake]
    var peer_method: String
    # lane w1031 (2026-12-29; an optimizer's join / leave, a DistributedProgram's): THE PEER THAT LISTENS. True: the peer
    # is the listening side (a Coordinator, port 0): made first, its `peer_method` (run) on a thread of its own BESIDE
    # ALL the lane's calls, whose TEXT values' VERIFY_PORT_MARK is the port it bound; the lane's calls (bind, join,
    # step, leave) are judged and digested as any multi-call lane's (core/verify_run.mojo `_calls_beside_listener`).
    # The side of many calls is the lane's and not the peer's because a peer's kind must take no lock (`_peer_lock_free`):
    # an optimizer and a Session take the process lock, a Coordinator none. Written from a peer's "listens": true.
    var peer_listens: Bool
    # lane leftovers3 (lm1b W-V2's three file lanes: TokenizedCorpus, TokenBatches, lm_corpus.prepare): `file_names[i]`
    # is written with `file_texts[i]` into the verify's scratch directory before the lane's makes (a corpus prepare
    # reads; a "{verify_dir}/<name>" value names it) and removed after the lane; a tamper run writes the first file
    # with its first byte + 1 (the lane's tamper). A FUNCTION lane's result-object field named in `state_fields` is a
    # STATE handle (prepare's `corpus`): its digest is the RESULT of `after`, the multi-call form run on that state
    # ("on" -1: the state; the call marked digest), never the handle number nor a member digest that walks paths.
    var file_names: List[String]
    var file_texts: List[String]
    var state_fields: List[String]
    var after: List[VerifyCall]
    # lane core-verify-commands (2026-12-07): `same_as` names ANOTHER lane whose digest this lane's must equal IN THE
    # SAME RUN (the old verify commands' properties: a resumed checkpoint ends where the uninterrupted run ends, a
    # reloaded program answers what the saved one answered): a run that gives two digests reports this lane DIFFERS
    # (its text names the other lane), whatever the references say; "" none (every lane before this lane). Written by
    # the generator from a lane's "same_as" key (WIRING W-VC2).
    var same_as: String
    # lane core-verify-commands: THE BUMP, how many units the tamper adds to the lane's first input word (its raw
    # little-endian word + bump; 1 the tamper's one ULP). A challenge run (the old `verify --challenge`) sets it from
    # the challenge (core/verify_documents.mojo `verify_challenge_bump`: 1 .. 255), so its tampered digests are a fixture
    # neither party chose; every other run leaves it 1. Never written by the generator.
    var bump: Int
    # THE EXPECTED ANSWER (2026-12-14; docs/plans/VERIFY_THROUGH_THE_PUBLIC_FUNCTIONS.md "Expected values in the same
    # fit"): the lane's outputs judged in the SAME fit that gives its digest (core/verify_run.mojo `_answer_check`: it
    # reads the fields the digest reads, so no second call and no download beside the digest's), against the
    # expectations its conformance case states: a function lane's case `expect` list (written by
    # tools/ops/gen_verify_table.py `expectation_lines` from capi/tests/conformance.d, the one source the C runner
    # capi/tests/function_smoke.c replays too) and the old verify commands' analytic oracles (a one-weight SGD step lands
    # on 1/2; name "", VERIFY_EXPECT_LEADING). Entry e: its output `expect_names[e]` ("" the digested call's first
    # numeric field), its VERIFY_EXPECT_* bits `expect_forms[e]`, its `expect_counts[e]` values (the next ones of
    # `expect_values`, in order) within `expect_tolerances[e]`, its text `expect_texts[e]` (exact or contained), its
    # dtype `expect_dtypes[e]` (-1 none) and its rank `expect_ranks[e]` (-1 none) with that many extents (the next ones
    # of `expect_extents`). Every list is empty, no allocation, for a lane that states none (its answer NONE). A lane's
    # answer is reported beside its digest outcome (VerifyOutcome.answer); a WRONG answer fails the lane.
    var expect_values: List[Float64]
    var expect_names: List[String]
    var expect_forms: List[Int]
    var expect_counts: List[Int]
    var expect_tolerances: List[Float64]
    var expect_texts: List[String]
    var expect_dtypes: List[Int]
    var expect_ranks: List[Int]
    var expect_extents: List[Int]
    # (2026-12-15) THE CALL EACH ENTRY JUDGES, for a multi-call lane (`calls`): entry e is judged on call
    # `expect_calls[e]`'s outputs (-1: the digested call's, as every entry of a lane with one call; VERIFY_CALL_ATTRIBUTES:
    # a fitted attribute of the lane's state, its shape). Empty (no
    # allocation) when every entry is -1; else one per entry (tools/ops/gen_verify_table.py `schema_expectations`).
    # Judged in the same run, on each call's kept RESULT fields (core/verify_run.mojo `_calls_digest`): no extra call
    var expect_calls: List[Int]
    # THE ANSWER TAMPER of this run (VERIFY_FLAG_TAMPER_ANSWER; set by the front, core/core_verify.mojo `_ask`, never
    # written by the generator): the lane's first expectation is moved before it is judged, so the lane must read WRONG
    var tamper_answer: Bool
    # lane core-asks (2026-12-08; genfix6's open W-DG7 row distributed.sequential_source): THE FIT FROM A SOURCE. > 0:
    # the lane's fit takes no X or y; the core verify writes the lane fixture's rows as one-step records of a batch-shard
    # directory (core/verify_batch_shards.mojo `batch_source_rows_write`: X's rows the records, y their targets; a
    # tamper run with X's first normal word + bump), makes a BatchSource on it (batch_size this, inputs ('steps',),
    # target 'targets', shuffle False) and gives it to the fit as `source`; 0 for every other lane. Written by the
    # generator from a lane's "fit_source": {"batch_size": k}.
    var source_batch: Int
    # lane verify-forms (2026-12-08; coverage round 4's "not covered"): THE FIT ON THE LANE'S OWN ARRAYS. Non-empty
    # `fit_arrays` ("X", "y": raw labels, a 2-D indicator, targets; the case-array data form of VerifyMake.fit_arrays):
    # the lane's own state is fitted through `fit_method` on these arrays instead of its fixture, y handed as the
    # caller holds it (MEMBER_CLASSES_GIVEN, routed by the core as the C library's call_named fit routes it; a 2-D y
    # carries MEMBER_Y_MATRIX). When `fit_method` has a fit_output (fit_transform) the digest is that output's: written
    # into a dst of `fit_dst_shape` / `fit_dst_dtype` (the caller's size, as capi/tests/smoke_p3prep.h sizes
    # MultiLabelBinarizer.fit_transform's dst: a label transformer's or TargetEncoder's width is known only after the
    # fit), or kept in a RESULT for a fit method that returns one (`fit_dst_dtype` -1); else the fitted state's. Empty
    # for every other lane. Written by the generator from a lane's "fit_output".
    var fit_arrays: List[VerifyArray]
    var fit_dst_shape: List[Int64]
    var fit_dst_dtype: Int
    # lane verify-in-core (2026-12-08; Andrew: "MOVE EVERYTHING TO CORE AND RUN INSIDE CORE"): a FUNCTION lane of
    # core/schema/verify_lanes.json (the old Python verify's lanes, one core lane each) calls the public function
    # `function_path` under a lane name of its own, so one function has as many lanes as the old verify had cases
    # ("" the lane's name is the path: every function lane of the conformance cases). Written by the generator from a
    # verify_lanes.json lane's "function".
    var function_path: String
    # lane verify-in-core: THE MODEL PART of the old Python verify (its per-lane `model` cell): after an estimator
    # lane's fit the fitted state's model file is written by the core's save body, loaded by its load body and the
    # loaded state's member digest must equal the fitted state's, else the lane is refused in words (core/core_verify.mojo
    # `_roundtrip_check`). False for every other lane. Written by the generator from a lane's "roundtrip": true.
    var roundtrip: Bool
    # lane verify-in-core: THE BATCH PART of the old Python verify (its `_batch_decl(_rows_calls(...))` cells): an
    # estimator lane whose one call reads X answers, row for row, the same bytes when its rows are called in two
    # halves (core/core_verify.mojo `_batch_check`). False for every other lane. Written by the generator.
    var batch: Bool
    # lane verify-in-core: THE OLD VERIFY'S REFUSAL CHECKS: non-empty, the lane's run must be refused in words holding
    # this text (core/core_verify.mojo `_refusal_digest`; its digest the text's SHA-256). Written by the generator from
    # a lane's "expect_refusal": "<words>".
    var expect_refusal: String
    # lane verify-in-core: THE OLD VERIFY'S sample_weight FITS: non-empty, one float32 weight per fixture row handed to
    # the lane's fit as its sample weights (MemberCall.weights; core/core_verify.mojo `_fixture_fit`). Written by the
    # generator from a lane's "sample_weight": [numbers].
    var fit_weights: List[Float32]
    # lane verify-in-core round 2: the lane's fit is ONE partial_fit on its fixture (MEMBER_OP_PARTIAL_FIT; the old
    # verify's partial_fit sweep), the fitted state digested. Written by the generator from "fit_partial": true.
    var fit_partial: Bool
    # lane verify-in-core round 2 (sub-lane P; the old verify's GradientBoosting eval_set / group_id / pairs fits and
    # Sequential's lengths / graph fits): THE FIT'S KEYWORD ARRAYS, given to the lane's fixture fit as the C library's
    # mojolearn_member_call_named gives a FIT its arrays: a fit method that declares an array block (C54: Sequential's
    # lengths, graph) gets them in its declared order (an absent optional one address 0), any other fit gets them by name
    # (core/member_fit_arrays.mojo `member_fit_arrays`: eval_set's items as entries keyed eval_set in order, group_id,
    # pairs, pairs_weight). Written by the generator from a fit keyword whose value is an array (or a list of arrays).
    var fit_block: List[VerifyArray]
    # lane verify-in-core round 2: `partial_fits` more partial_fit calls on the same fixture after the lane's fit (the
    # old verify's warm-start lanes: MLP partial_fit x2, an RNN's partial_fit after fit). Written from "partial_fits": k.
    var partial_fits: Int
    # lane verify-in-core round 2: THE VALUE TAMPER of a function lane whose inputs are values only (mcrisk's
    # simulations, read_nmtran's control stream): the value named `tamper_value` moves under VERIFY_FLAG_TAMPER (a FLOAT
    # by `bump` float32 ULPs, an INT by `bump`, a TEXT's first ASCII digit by `bump`). Written from "tamper_value".
    var tamper_value: String
    # lane verify-in-core round 2: a lane's BINARY FILES (VerifyLane.file_names / file_texts): `file_binary[k]` True
    # when file_texts[k] holds the file's bytes as hex (a safetensors checkpoint, an ONNX model), `file_tamper[k]` the
    # byte the tamper moves in it (-1: none; the first file with one takes the tamper). Both empty for a lane of text
    # files only (the old rule: the first file's first byte). Written by the generator from "files".
    var file_binary: List[Bool]
    var file_tamper: List[Int]
    # lane verify-in-core round 2 (the old get/set_params lanes): set_params on the lane's state (the C library's
    # mojolearn_estimator_set_params body, core/member_host_params.mojo `member_host_set_params`) with these values,
    # after its construction (and its first fit when `set_after_fit`: then the lane fits again; a verify test with no
    # fixture fit whose calls fit it: after the first call, and the later calls read the carried fit). Empty for every
    # other.
    var set_keys: List[String]
    var set_values: List[SchemaValue]
    var set_after_fit: Bool
    # lane verify-in-core round 2 (the old optim-io-capability lane): the lane's expect_refusal is the CPU column's; a
    # GPU column (which serves what the CPU library refuses) reports NOT_ON_COLUMN. Written from "refusal_column": "cpu".
    var refusal_cpu_only: Bool
    # THE CPU ROUTE (2026-12-17; was `cpu_column`, which kept such a lane off every GPU column). The lane makes a state
    # with device='cpu', or of a class served on the CPU only (none today): VERIFY_CPU_ROUTE_FORWARD. Every
    # construction of the verify goes through the C functions (core/verify_c.mojo), and a GPU library's C functions
    # forward such a construction, and every later call of the state, to the CPU column's library beside it
    # (core/column_forward.mojo): so on a GPU column the lane runs THROUGH THAT FORWARD (in the serial pass), refused in
    # words when no CPU library is beside this one, and its state must be the CPU library's (core/verify_run.mojo
    # `_made`: a GPU library that answered device='cpu' itself is refused, since the bits are equal by design). Its
    # digest is held to its reference and, by same_as, to its twin run on this column. VERIFY_CPU_ROUTE_REPEAT: the
    # lane's source is its same_as twin's but for device='cpu', so on the CPU column (where device='cpu' is the
    # library's own) it would only repeat the twin: NOT_ON_COLUMN there. Written by tools/ops/gen_verify_table.py
    # `coverage_lanes` (no key in a lane's JSON); VERIFY_CPU_ROUTE_NONE for every other lane (one Int test a lane run).
    var cpu_route: Int
    # lane fault-arms (2026-12-09; the old get_params lanes' read part, bindings/params_metadata_native_door.mojo
    # `_read_inner` and the family doors' get_params): after the lane's digest, get_params()[name] of the lane's state
    # for each name (the C library's mojolearn_estimator_get_param body, core/member_host_params.mojo
    # `member_host_param_value`), "*" its parameter names (`member_host_param_names`, deep False); their text joins the
    # digest (core/verify_run.mojo `_params_digest`). Written from a lane's "params"; empty for every other lane.
    var param_reads: List[String]
    # lane doors-device (P1): the whole lane runs inside a caller-held resident scope of its thread, floor 0
    # (core/resident_scope.mojo; core/verify_run.mojo `_lane_digest`). Written from "resident": true; such a lane is
    # paired by same_as with its scope-less twin (the same digest with and without the scope)
    var resident: Bool
    # THE CPU ROUTE RERUN (lane w520-v1, 2026-12-20; AGENTS.md "No duplicates; what can be a parameter is a parameter":
    # replaces the 17 `.cpu` twin lanes, each its twin's source with device='cpu' and held to it by same_as). Non-empty:
    # after the lane's untampered digest, the lane runs a SECOND time with these values set (replaced, or added) in its
    # own construction (`cpu_rerun_call` -1) or in the values of its MAKE call `cpu_rerun_call`, as THE CPU ROUTE
    # (VERIFY_CPU_ROUTE_FORWARD: on a GPU column every device='cpu' state is made by the CPU column's library beside this
    # one through the C functions' forward, core/verify_run.mojo `_made`), and must give the same digest
    # (core/verify_run.mojo `_cpu_rerun_check`). The generator writes device='cpu' first, then any other value of the
    # twin it replaces (threaded=False: the single-thread arm). On the CPU column, where device='cpu' is the library's
    # own, the rerun runs only when it sets a value besides device. Written from a lane's "cpu_rerun"; empty for every
    # other lane (one length test a lane run)
    var cpu_rerun_keys: List[String]
    var cpu_rerun_values: List[SchemaValue]
    var cpu_rerun_call: Int
    # THE PACKAGED MODELS (lane w526, 2026-12-21; Andrew: MNIST-12, MobileNet V3 Small and BERT-Tiny in the public
    # verify): `package_files[k]` a model file the package ships in its models directory (never in a compiled library:
    # core/verify_scratch.mojo `verify_models_path` finds it at run time), `package_sha256[k]` the SHA-256 its catalog
    # entry pins (transformer/model_catalog.json "package"). Before the lane's makes the core reads each file and
    # refuses the lane when its SHA-256 is not the pinned one (core/verify_run.mojo `_package_check`); the lane's values
    # name it "{models_dir}/<file>". Written by the generator from a "files" entry of the "catalog" form; empty for every
    # other lane (one length test a lane run).
    var package_files: List[String]
    var package_sha256: List[String]
    # THE WRITE-BACK (lane w682c, 2026-12-23; core/admission_array.mojo): a FUNCTION lane's array given in ANOTHER
    # LAYOUT, as a caller's strided view, column-major tensor or reversed view is lent: `strided_keys[i]` names the
    # array of axis i's ELEMENT stride `strided_steps[i]` (one entry per axis, in axis order; any sign, 0 a broadcast
    # axis), the array's C-order values laid at those strides in a buffer of the run's own (the gaps zero) and handed
    # as a mojolearn_strided descriptor (core/verify_run.mojo `_function_digest_with`). `written_arrays` names the
    # arrays the call writes in place that the lane reads back after it: each the field of its key, its buffer's
    # every element in MEMORY order (the gaps of a strided one included, so an element written outside its view shows),
    # judged by the lane's expectations and digested beside the RESULT; on a refused call the run checks that every
    # such buffer is unchanged, byte for byte, and fails the lane otherwise. Written by the generator from an array's
    # "strides" and the verify form's "written"; empty for every other lane (one length test a lane run).
    var strided_keys: List[String]
    var strided_steps: List[Int]
    var written_arrays: List[String]
    # ONE FIT, SEVERAL DIGESTED CALLS (lane w520-v1, 2026-12-20; B3 of docs/plans/NO_DUPLICATES_2026-12-20_lanes_tools.md:
    # 266 lanes in 100 groups each refitted one model to digest another method): a RIDER is a lane with its OWNER's
    # construction, makes, fixture and fit and its own digested call (an estimator lane's `call_method`; a function
    # lane's `digest_make`), recorded and judged under its own name and reference. When its owner runs in the same verify
    # run, the rider's call runs on the owner's fitted state and the rider does not fit again (core/core_verify.mojo
    # `_outcomes_of`, core/verify_run.mojo THE RIDERS); selected alone it runs whole, as the lane it is (the same digest
    # by construction). The ONE place that names a rider's owner is the front's index (core/verify_table.mojo
    # VERIFY_LANE_OWNERS, `verify_lane_owner`; tools/ops/gen_verify_table.py from an owner's "digests" list,
    # tools/ops/gen_member_schema.py `_rider_lanes`). Audit w520-v1a: a VerifyLane.fit_of field that no code read (a
    # second copy of the index's owner in every packed row) is removed.

    def __init__(out self, var name: String, kind: Int, var expected: String, gpu_only: Bool):
        self.name = name^
        self.estimator = String("")  # "": the lane's own name (no copy per lane)
        self.kind = kind
        self.expected = expected^
        self.gpu_only = gpu_only
        self.fixture = 0
        self.fit_form = VERIFY_FIT_XY
        self.before_fit = False
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.fit_keys = List[String]()
        self.fit_values = List[SchemaValue]()
        self.arrays = List[VerifyArray]()
        self.fit_method = String("fit")
        self.makes = List[VerifyMake]()
        self.refs = List[VerifyRef]()
        self.grid = List[VerifyGrid]()
        self.call_method = String("")
        self.call_input = VERIFY_INPUT_NONE
        self.call_keys = List[String]()
        self.call_values = List[SchemaValue]()
        self.digest_make = -1
        self.calls = List[VerifyCall]()
        self.digest_call = -1
        self.calls_first = False
        self.ref_keys = List[String]()
        self.ref_calls = List[Int]()
        self.fill_method = String("")
        self.fill_rule = 0
        self.fill_keys = List[String]()
        self.fill_values = List[Int]()
        self.shards = False
        self.skip_fields = List[String]()
        self.saved_keys = List[String]()
        self.saved_makes = List[Int]()
        self.peer = List[VerifyMake]()
        self.peer_method = String("")
        self.peer_listens = False
        self.file_names = List[String]()
        self.file_texts = List[String]()
        self.state_fields = List[String]()
        self.after = List[VerifyCall]()
        self.same_as = String("")
        self.bump = 1
        self.expect_values = List[Float64]()  # (the expected answer: empty, no allocation, for a digest-only lane)
        self.expect_names = List[String]()
        self.expect_forms = List[Int]()
        self.expect_counts = List[Int]()
        self.expect_tolerances = List[Float64]()
        self.expect_texts = List[String]()
        self.expect_dtypes = List[Int]()
        self.expect_ranks = List[Int]()
        self.expect_extents = List[Int]()
        self.expect_calls = List[Int]()  # (empty: every entry is the lane's one judged call's)
        self.tamper_answer = False
        self.source_batch = 0
        self.fit_arrays = List[VerifyArray]()  # lane verify-forms: empty, no allocation, for every other lane
        self.fit_dst_shape = List[Int64]()
        self.fit_dst_dtype = -1
        self.function_path = String("")  # lane verify-in-core: "" the lane's name is the function's path
        self.roundtrip = False
        self.batch = False
        self.expect_refusal = String("")
        self.fit_weights = List[Float32]()
        self.fit_partial = False
        self.fit_block = List[VerifyArray]()  # lane verify-in-core round 2: empty, no allocation, for every other lane
        self.partial_fits = 0
        self.tamper_value = String("")
        self.file_binary = List[Bool]()
        self.file_tamper = List[Int]()
        self.set_keys = List[String]()
        self.set_values = List[SchemaValue]()
        self.set_after_fit = False
        self.refusal_cpu_only = False
        self.cpu_route = VERIFY_CPU_ROUTE_NONE  # every lane's states on its own column unless the generator marks it
        self.param_reads = List[String]()  # lane fault-arms: empty, no allocation, for every other lane
        self.resident = False
        self.cpu_rerun_keys = List[String]()  # lane w520-v1: no CPU route rerun (empty, no allocation)
        self.cpu_rerun_values = List[SchemaValue]()
        self.cpu_rerun_call = -1
        self.package_files = List[String]()  # lane w526: no packaged model (empty, no allocation)
        self.package_sha256 = List[String]()
        self.strided_keys = List[String]()  # lane w682c: no array in another layout, none read back (no allocation)
        self.strided_steps = List[Int]()
        self.written_arrays = List[String]()

    def __init__(out self, var name: String, kind: Int, var expected: String, gpu_only: Bool, fixture: Int,
                 fit_form: Int):
        """An estimator lane with its fixture and fit form (lane verify-compact, 2026-12-10: the generated tables,
        tools/ops/gen_verify_table.py `lane_lines`, give them here instead of two lines per lane)."""
        self = Self(name^, kind, expected^, gpu_only)
        self.fixture = fixture
        self.fit_form = fit_form

    def states_answer(self) -> Bool:
        """Whether the lane states an expected answer (values, structure or refusal words): its answer is then judged
        (CORRECT / WRONG / UNJUDGED), else it is NONE. Two length tests a lane."""
        return len(self.expect_names) > 0 or self.expect_refusal.byte_length() > 0

    def builds(self) -> Bool:
        """The lane makes other states first, or hands its state a grid, or runs several calls, or writes its shard
        fixture, or runs a loopback peer, or remakes its state by set_params (run serially: module note of
        core/core_verify.mojo, PARALLEL PLAN)."""
        return (len(self.makes) > 0 or len(self.refs) > 0 or len(self.grid) > 0 or len(self.calls) > 0
                or self.fill_method.byte_length() > 0 or self.shards or len(self.peer) > 0
                or len(self.file_names) > 0 or self.source_batch > 0 or len(self.set_keys) > 0)


struct VerifyFixture(Movable):
    """One conformance fixture (tools/ops/gen_member_schema.py `fixtures()`): row-major float32 X, float32 y, int32 class
    codes and their count."""
    var name: String
    var rows: Int
    var cols: Int
    var x: List[Float32]
    var y: List[Float32]
    var codes: List[Int32]
    var classes: Int
    # interface version 13 (lane wire-core; contract A6 / B5 6): the TEXT fixture (lane LM1 G8, fixture 14): `bytes` the
    # documents' UTF-8 bytes back to back (X: U8 1 x len), `lengths` each document's byte count (y: I64 d x 1); the
    # SEQUENCE fixtures (lane NN3, 15 / 16): `steps` the L of a rank-3 X (rows B, cols L * d). Empty / 0 otherwise
    var bytes: List[UInt8]
    var lengths: List[Int64]
    var steps: Int

    def __init__(out self, var name: String, rows: Int, cols: Int, var x: List[Float32], var y: List[Float32],
                 var codes: List[Int32], classes: Int):
        self.name = name^
        self.rows = rows
        self.cols = cols
        self.x = x^
        self.y = y^
        self.codes = codes^
        self.classes = classes
        self.bytes = List[UInt8]()
        self.lengths = List[Int64]()
        self.steps = 0
        # lane wire-core3 (contract B7; FIXTURES 14-16, tools/ops/gen_member_schema.py `fixtures`): the forms the core
        # hands. "text": x's 44 values are the documents' bytes, y their lengths. "sequence_d8" (B 2, L 6) and
        # "sequence_d32" (B 1, L 5): the B L rows of d_model values as B rows of L * d with L steps. Once per lane
        if self.name == "text":
            for k in range(len(self.x)):  # small-loop(the fixture's bytes: 44)
                self.bytes.append(UInt8(Int(self.x[k])))
            for k in range(len(self.y)):  # small-loop(the documents: two)
                self.lengths.append(Int64(Int(self.y[k])))
        elif self.name == "sequence_d8" or self.name == "sequence_d32":
            var b = 2 if self.name == "sequence_d8" else 1
            var steps = self.rows // b
            self.cols = self.cols * steps
            self.rows = b
            self.steps = steps


# THE PAIR HELPERS (`_kv`, `_ki`, `_kf`, `_kb`, `_kt`, `_kn`, `_kc`; lane verify-compact, 2026-12-10) are deleted (lane
# w55-fn-verify-tables, 2026-12-13): only the generated unit tables called them, and those are packed rows now. A pair
# helper of a lane's statements (tools/ops/gen_verify_table.py `pair_line`: the generator's intermediate form) is
# packed as the two appends it stood for; the SchemaValue each built is core/verify_decode.mojo
# `verify_value_decode`'s forms VERIFY_VALUE_INT .. _NONE. Recoverable at 9a78c2e080 (this file before the deletion).


@always_inline
def _nibble(c: UInt8) -> UInt8:
    """One lowercase or uppercase hex digit's value (the generator writes lowercase)."""
    if c >= 97:
        return c - 87
    if c >= 65:
        return c - 55
    return c - 48


def verify_hex_bytes(text: String) -> List[UInt8]:
    """The bytes of a hex text (two digits a byte): a function lane's array as the generator writes it. Once per
    lane run, a few kilobytes at most."""
    var raw = text.as_bytes()
    var n = len(raw) // 2
    var out = List[UInt8](length=n, fill=UInt8(0))
    for i in range(n):  # small-loop(the bytes of one lane array, once per lane run)
        out[i] = (_nibble(raw[2 * i]) << 4) | _nibble(raw[2 * i + 1])
    return out^
