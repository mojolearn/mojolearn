# SPDX-License-Identifier: Apache-2.0
# The native owner of the x_prep imputers, discretizer and encoders:
# SimpleImputer and KBinsDiscretizer. Each public fit, transform,
# inverse_transform and fit_transform is one call into prep_encode_c, which
# checks the parameters, builds the x_prep program the Python `_Prog` built
# (the same stages, operands and order, so the same bits), runs it through
# the shared transport (bindings/x_prep_native_owner_door.mojo `xprep_run_records`) and
# stores the fitted attributes under the names, types and dtypes the Python
# set. fit_transform converts X once and hands the converted X to the
# transform program.
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_error_class import error_without_class
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.native_prepared_owner_unpack import prepared_get, prepared_put
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_contains
from bindings.prep_native_estimator_door import prep_native_split
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_wrap_array, classical_address
from bindings.scaler_door_unpack import _input
from bindings.scaler_lifecycle_native_door import _entries, scaler_entries
from bindings.prep_owner_route_unpack import (
    prep_route_context, prep_route_caps, prep_route_vendor_used, prep_context_numeric_mode_used)
# Lane pyout-w4g-L6: the shared checks, `_missing_mark`, `_qselect`, `enc_caps` and IDN_STATS_BLOCKED moved unchanged
# to a leaf (the Prep member admission leaf and the public adapters this door calls import them without a cycle).
from bindings.prep_encode_words_unpack import (
    _kbins_strategy, _spline_fused, _spline_checks, IDN_STATS_BLOCKED, _truth, _is_str, _real_like,
)
# Lane pyout-w5-L6: the category encoders' UNPACK helpers moved unchanged to a leaf (the Prep member's encoder
# admission leaf imports them without a cycle). `_record_sizes` is read by no code here any more: it stays imported
# because bindings/prep_select_native_door.mojo and prep_mutual_info_native_door.mojo import it from this door
# (lane 7's files; repoint them to the leaf when they are next edited).
from bindings.prep_encode_cats_unpack import (
    _fast_unique, _cls2_cat, _category_record, _check_infrequent_params, _record_sizes,
)
# Lane pyout-w5-L6 (wave 5b): OrdinalEncoder / OneHotEncoder / TargetEncoder are the public adapters over the Prep
# member kinds 10 / 11 / 12; TargetEncoder's parameter check moved to its UNPACK leaf (imported back).
from providers.python.prep_encoder_public_door import encoder_public_fit, encoder_public_transform, encoder_public_inverse
from providers.python.prep_target_public_door import target_public_fit, target_public_transform
from bindings.prep_target_unpack import _target_check
from core.prep_member import PREP_KIND_ORDINAL, PREP_KIND_ONEHOT
from providers.python.prep_imputer_public_door import imputer_public_fit, imputer_public_transform
from providers.python.prep_spline_public_door import spline_public_fit, spline_public_transform
from providers.python.prep_kbins_public_door import kbins_public_fit, kbins_public_transform, kbins_public_inverse
from bindings.x_prep_native_owner_door import xprep_storage, xprep_take, xprep_values, xprep_run_records, xprep_caps
from bindings.prep_encode_prog_run import (
    EncProgram, OUT_MIN_WORDS, OUT_MARK,
    enc_col_stats)
from bindings.prep_encode_kbins_run import enc_seed_words
from bindings.prep_encode_target_run import target_fold_table_clear, target_fold_sizes
from bindings.prep_encode_cats_run import (
    CatFit, CatFitPlan, CatBlock, CAT_FIT_UNIQUE, CAT_FIT_SCAN, CAT_FIT_PACK_SORT,
    CAT_FIT_PACK_PRESENT, cat_fit_stage, cat_auto_held)
# Lane L6g: the public score functions run on the Select member (`prep_encode_scores_call`).
from bindings.member_owner_unpack import MemberOwner
from core.member_abi import MemberMatrix, member_new, member_free, MEMBER_OP_FIT, MEMBER_I32
from core.member_families import MEMBER_FAMILY_SELECT
from core.select_member import (
    SELECT_KIND_KBEST, SELECT_KBEST_SCORE_COUNT, SELECT_SCORE_F_CLASSIF, SELECT_SCORE_CHI2, SELECT_SCORE_F_REGRESSION,
    SELECT_SCORE_R_REGRESSION, SELECT_SCORES_IN_ARENA, SELECT_Y_OF_ROWS, select_kbest_dst_words,
)
# Audit lane A6g (item 4a): where the image publishes no Select member the functions take their door's route
# (`prep_function_route` decides once per call; `_scores_door`, the category fit restored for mutual_info's).
from providers.python.member_prep_route_unpack import prep_function_route
from bindings.prep_encode_select_run import (
    ScoreClassif, ScorePearson, ScorePlan, score_classif_stage, score_pearson_stage)
from providers.python.prep_binarizer_public_door import prep_record_x, prep_member_call_pinned
from bindings.x_prep_native_owner_run import xprep_r3, XprepCaps
from bindings.public_lifecycle_owner_door import lifecycle_begin, lifecycle_end, lifecycle_complete, lifecycle_result
from bindings.classical_validate_unpack import classical_estimator_name
from bindings.prep_stateless_native_door import _name
from providers.python.select_public_door import kbest_public_fit
from bindings.prep_stateless_words_unpack import _int_like, _repr, _fam
from bindings.classical_labels_door import labels_address, classical_encode_labels
from bindings.admitted_input_unpack import admit_f32, admit_ids, admitted_vector
from core.hotpath_impl import check_indices_i64
from core.hotpath_impl_rows import assign_fold_i64, count_fold_hits_i64
from bindings.py_optional import py_or_none
from bindings.py_error_raise import native_error_raise, ERR_ATTRIBUTE, ERR_IMPORT, ERR_NOT_IMPLEMENTED, ERR_PENDING, ERR_RUNTIME, ERR_TYPE
from bindings.py_scalars import builtin_types

comptime F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime I32P = MutPointer[Int32, MutUntrackedOrigin]

# x_prep_idn_fam bits 2 IDN_CLASS_ONEPASS and 4 IDN_SELECT_BLOCKED.
comptime IDN_CLASS_ONEPASS = 2
comptime IDN_SELECT_BLOCKED = 4
# `_NONE`: a stage's "no operand" word.
comptime NONE = -1


# ---------------------------------------------------------------- programs
struct EncProg(Movable):
    """The door of one x_prep program (lane encprog-typed, 2026-11-12): the
    typed program (bindings/prep_encode_prog_run.mojo `EncProgram`: layout,
    stages, input records, native parameter lists) and the Python owner of
    each caller-buffer input record, held for the run. `run` is UNPACK (each
    owner's address, resident slot or DeviceRows fields), the typed run with
    the GIL released (bindings/x_prep_native_owner_run.mojo `xprep_execute`),
    then the arena read back by the callers (PACK)."""
    var prog: EncProgram
    var owners: List[PythonObject]

    def __init__(out self) raises:
        self.prog = EncProgram(xprep_r3("work"))
        self.owners = List[PythonObject]()

    def alloc(mut self, words: Int) -> Int:
        return self.prog.alloc(words)

    def scratch(mut self, words: Int) -> Int:
        return self.prog.scratch(words)

    def work(mut self, words: Int) -> Int:
        return self.prog.work(words)

    def output(mut self, words: Int, entries: PythonObject) raises -> Int:
        # Below OUT_MIN_WORDS, or on a binding without an output region
        # (the host column), the output is host words.
        # TOMBSTONE: MOJOLEARN_XPREP_FAST_OUT_OFF (NOISE: B kept large outputs as host words on a binding with an output region; A/B abn9 NVIDIA L40S, 48 cells 0.91-1.13 arm/base, median 1.00) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
        # Restore: git apply experiments/removed/MOJOLEARN_XPREP_FAST_OUT_OFF.patch; record in docs/TOMBSTONES.md.
        var region = words >= OUT_MIN_WORDS and py_get(entries, "x_prep_run_out") is not None
        return self.prog.output(words, region)

    def _record(mut self, record: PythonObject, words: Int) -> Int:
        self.owners.append(record)
        return self.prog.input(words, len(self.owners) - 1)

    def put(mut self, value: PythonObject, words: Int) raises -> Int:
        # A float32 (or int32-word) contiguous buffer of `words` words.
        if words <= 0:
            return self.prog.alloc(words)
        return self._record(Python.tuple(0, value, PythonObject(None), words, 1), words)

    def own(mut self, value: PythonObject, words: Int) raises -> Int:
        """UNPACK of a caller buffer for a typed stage builder: the float32
        (or int32-word) contiguous buffer `value` of `words` words becomes
        an owner of this program, held for the run. Returns its owner index;
        the builder records it (`enc_input`, bindings/prep_encode_prog_run.mojo)
        where `put` recorded it, so the arena layout is the builder's."""
        self.owners.append(Python.tuple(0, value, PythonObject(None), words, 1))
        return len(self.owners) - 1

    def own_x(mut self, values: PythonObject) -> Int:
        # `own` of X as `xprep_values` converted it (host words or device rows).
        self.owners.append(values)
        return len(self.owners) - 1

    def put_inout(mut self, value: PythonObject, words: Int) raises -> Int:
        # `_Prog.put(arr, inout=True)`: a stage rewrites these words and the
        # caller reads them after the run, so they come back from the device.
        var offset = self.put(value, words)
        self.prog.inout(offset, words)
        return offset

    def put_x(mut self, values: PythonObject) raises -> Int:
        # X as `xprep_values` converted it (host words or device rows).
        return self._record(values, Int(py=values[3]) * Int(py=values[4]))

    def put_floats(mut self, values: List[Float64], context: PythonObject) raises -> Int:
        # `_Prog.put_list`: the values rounded to float32 ([0.0] when empty),
        # program-owned native words.
        return self.prog.put_floats(values)

    def put_ints(mut self, values: List[Int], context: PythonObject) raises -> Int:
        # `_Prog.put_ints`: int32 words ([0] when empty), program-owned.
        return self.prog.put_ints(values)

    def run(mut self, entries: PythonObject, context: PythonObject) raises -> PythonObject:
        """`_Prog.run`: the output region (when there is one) past the host
        arena and the scratch, then the scratch past the host arena; returns
        (arena, output store)."""
        return self.run_caps(entries, context, xprep_caps(entries))

    def run(mut self, entries: PythonObject, context: PythonObject, model: PythonObject) raises -> PythonObject:
        """`run` of an estimator's operation: the image's capabilities and
        its transport entry come from the estimator's device route (one
        record read, one pointer compare) when it holds this selection, in
        place of the by-name reads of `xprep_caps`; read as before otherwise."""
        var caps = prep_route_caps(model, entries)
        return self.run_caps(entries, context, caps if caps.held else xprep_caps(entries))

    def run_caps(mut self, entries: PythonObject, context: PythonObject, caps: XprepCaps) raises -> PythonObject:
        self.prog.check_bound()
        var host = self.prog.host
        var scratch = self.prog.scratch_size
        var out_words = self.prog.out_words
        var device_scratch = scratch > 0 and (caps.has_out or caps.has_scratch)
        var arena = xprep_storage(host + (0 if device_scratch else scratch), context)
        var store = xprep_storage(out_words, context) if out_words > 0 else PythonObject(None)
        xprep_run_records(arena, host, scratch, store, out_words, self.prog.stage_words(), self.prog.inputs,
                          self.owners, entries, context, out_words, self.prog.inout_ranges, caps)
        return Python.tuple(arena, store)


def _fitted_flat(owner: PythonObject, name: String, value: PythonObject, context: PythonObject) raises -> PythonObject:
    """(value, flat float32 vector, words) of a fitted field: `_input`'s
    admission and conversion of `value`, kept in the prepared-owner registry
    keyed weakly by the model (one slot per field name, never in the model's
    `__dict__`) and reused while the field holds the same object (perf2-prep).
    The record is kept only when the admission returned `value` itself (an
    exact float32 C-order Array): the program then reads the live words on
    every call, so an in-place write is always seen. A converted copy (a
    float64 or strided array assigned by the user) is never kept: it is
    converted per call, so an in-place write into the source is seen too
    (hazard class A, p3-prep)."""
    var mods = NativeModules()
    var slot = String("prep_encode_fitted_v1:") + name
    var record = prepared_get(mods, slot, owner)
    if record is not None and record[0] is value:
        return record
    var flat = _input(value, 1, False, context)
    record = Python.tuple(value, flat, Int(py=flat.size))
    prepared_put(mods, slot, owner, record if flat is value else PythonObject(None))
    return record


def _word(ran: PythonObject, offset: Int) raises -> Float32:
    return F32P(unsafe_from_address=Int(py=ran[0][1]))[offset]


def _iword(ran: PythonObject, offset: Int) raises -> Int:
    return Int(I32P(unsafe_from_address=Int(py=ran[0][1]))[offset])


def _take1(ran: PythonObject, offset: Int, count: Int, context: PythonObject) raises -> PythonObject:
    # `_Prog.get(off, count)`: a 1-D float32 Array.
    if offset == OUT_MARK:
        return xprep_take(ran[1][0], 0, count, 0, context["output_context"])
    return xprep_take(ran[0][0], offset, count, 0, context["output_context"])


def _take2(ran: PythonObject, offset: Int, rows: Int, cols: Int, context: PythonObject) raises -> PythonObject:
    # `_Prog.get(off, (rows, cols))`: a C-order float32 Array.
    if rows * cols == 0:
        return classical_wrap_array(py_call(context["array_type"], "f"), Python.tuple(rows, cols), "<f4", "C", context["output_context"])
    if offset == OUT_MARK:
        return xprep_take(ran[1][0], 0, rows, cols, context["output_context"])
    return xprep_take(ran[0][0], offset, rows, cols, context["output_context"])


# Lane pyout-w5-L6: `_int_list` moved unchanged to bindings/prep_encode_cats_pack.mojo (imported back).


# Lane pyout-w5-L6: `_list_text` moved unchanged to bindings/prep_encode_cats_unpack.mojo (imported back).


# ---------------------------------------------------------------- shared stages
def _cs(mut p: EncProg, mode: PythonObject, entries: PythonObject, xo: Int, n: Int, d: Int, out_buf: Int, variance: Bool = True) raises:
    """`_cs`: col_stats' six rows of d at `out`. UNPACK of the image's
    family word (IDN_STATS_BLOCKED, IDENTICAL), then the typed stages
    (bindings/prep_encode_prog_run.mojo `enc_col_stats`)."""
    enc_col_stats(p.prog, (_fam(mode, entries) & IDN_STATS_BLOCKED) != 0, xo, n, d, out_buf, variance)


def _seed_words(lo: Int, hi: Int) -> List[Int]:
    # `_seed_words` / `put_ints`: the words as signed int32.
    return enc_seed_words(lo, hi)


# ---------------------------------------------------------------- shared checks
def _fitted(model: PythonObject) raises:
    # `_check_fitted`.
    if not py_contains(py_fields(model), "n_features_in_"):
        raise Error("RuntimeError: mojolearn: this " + _name(model) + " instance is not fitted yet")


# Lane pyout-w5-L6: `_check_width` moved to bindings/prep_encode_cats_unpack.mojo (imported back; the public encoder
# adapter reads it too).


def _default_mode(context: PythonObject) raises -> PythonObject:
    # `_mode()`: the process numeric mode.
    return context["backend_fields"]["_DEFAULT_MODE"]


# Lane pyout-w5-L6: `_index_list` and `_to_floats` (SimpleImputer's and the encoders' converters), `_floats`,
# `_str_text`, `_fast_unique`, `_cls2_cat`, `_c08_route`, `_cat_values`, the fitted category record
# (`_category_record` and its helpers), `encode_given_words`, `encode_min_frequency`, `encode_drop_given`,
# `encode_drop_word` and `_check_infrequent_params` (with `_integral`, `_is_bool`, `_cmp`) moved unchanged to the leaf
# bindings/prep_encode_cats_unpack.mojo (imported back above): the Prep member's encoder admission leaf imports them
# without a module cycle.
# Lane pyout-w5-L6: `_check_weights` (KBinsDiscretizer's and SplineTransformer's weights program) is the Prep
# member's `_weights_check` (core/prep_member.mojo); its last caller, the fused spline fit, moved there.


# ---------------------------------------------------------------- categories
# Lane L6g (pyout-w6-FW): `_fit_category_words` is deleted (its last caller, LabelEncoder's list fit, runs on the Prep
# member kind 18: `_fit_label_words` / `_label_cat_try`). mutual_info's discrete block runs on the Select member
# (core/select_member.mojo `_fit_mi_discrete`). Audit lane A6g (item 4a): where the image publishes no Select member
# (`prep_function_route` False) mutual_info takes its door's route again, so the category fit it ran is restored
# UNCHANGED from 669693896f^ as that route (`_cat_fit_pack`, `_cat_fit_try`, `_cat_fit`, `_fit_categories_caps`,
# `_fit_categories`, `_cat_block` below); bindings/prep_mutual_info_native_door.mojo `_mutual_info_door` is its one
# caller.
def _cat_fit_pack(ran: PythonObject, plan: CatFitPlan, n: Int, d: Int, context: PythonObject) raises -> PythonObject:
    """PACK of a category fit: the list of the d float32 category Arrays;
    None when a packed plan did not hold the values (a column that does not
    suit the presence flags, or more values than the packed region)."""
    # Lane L6g (pyout-w6-FW): the packed plan's check (its overflow flags, then its counts against the region) is
    # the one typed body the Prep member's category fit reads (bindings/prep_encode_cats_run.mojo `cat_auto_held`,
    # the same words in the same order; this door held a copy of it). What is left here is PACK: one float32 Array
    # per column, sliced from the run's words by its count word.
    var out = Python.list()
    if not cat_auto_held(Int(py=ran[0][1]), plan, d):
        return PythonObject(None)
    var o = 0
    for c in range(d):  # list-output: one Array per column of the public category list (feature count)
        var count = Int(_word(ran, plan.counts + c))
        _ = py_call(out.append, _take1(ran, (plan.values + o) if plan.packed else (plan.values + c * n), count,
                                       context))
        o += count
    return out


def _cat_fit_try(values: PythonObject, words: List[Float64], n: Int, d: Int, route: Int, entries: PythonObject,
                 caps: XprepCaps, context: PythonObject) raises -> PythonObject:
    """One category fit program on `route`: X as `xprep_values` converted it
    (an owner of the program), or, when `values` is None, the n label words
    `words` as program-owned float32 words (one column)."""
    # UNPACK
    var p = EncProg()
    var x = NONE
    var held = NONE
    if values is None:
        held = p.prog.put_floats(words)
    else:
        x = p.own_x(values)
    # RUN: the typed stages (bindings/prep_encode_cats_run.mojo), then the typed run.
    var plan = cat_fit_stage(p.prog, CatFit(n, d, x, held, route))
    var ran = p.run_caps(entries, context, caps)
    # PACK
    return _cat_fit_pack(ran, plan, n, d, context)


def _cat_fit(values: PythonObject, words: List[Float64], n: Int, d: Int, mode: PythonObject, entries: PythonObject,
             caps: XprepCaps, context: PythonObject) raises -> PythonObject:
    # The image's route, read once: the packed program first where the FAST
    # image has it, then the sort with a run scan or with unique_cols.
    var fast = _fast_unique(mode, entries)
    var cls2 = _cls2_cat(mode, entries)
    if (cls2 & 1) != 0 and fast:
        var got = _cat_fit_try(values, words, n, d, CAT_FIT_PACK_PRESENT if (cls2 & 2) != 0 else CAT_FIT_PACK_SORT,
                               entries, caps, context)
        if got is not None:
            return got
    return _cat_fit_try(values, words, n, d, CAT_FIT_SCAN if fast else CAT_FIT_UNIQUE, entries, caps, context)


def _fit_categories_caps(values: PythonObject, mode: PythonObject, entries: PythonObject, caps: XprepCaps,
                         context: PythonObject) raises -> PythonObject:
    """`_fit_categories`: per column the sorted distinct values (-0.0 folded
    into 0.0), on the image and capabilities of the estimator's operation."""
    return _cat_fit(values, List[Float64](), Int(py=values[3]), Int(py=values[4]), mode, entries, caps, context)


def _fit_categories(values: PythonObject, mode: PythonObject, entries: PythonObject, context: PythonObject) raises -> PythonObject:
    # `_fit_categories_caps` for a stateless caller (no estimator route): the
    # image's capabilities read from `entries` by name.
    return _fit_categories_caps(values, mode, entries, xprep_caps(entries), context)


# Lane pyout-w5-L6: `_f32_array` moved unchanged to bindings/prep_encode_cats_pack.mojo. Wave 5b: its last users
# here (TargetEncoder's fit) moved to the Prep member, so `_fit_categories_with_codes` (the C08 category program),
# `_sizes`, `_codes`, `_unknown_columns` and `_given_categories` are deleted with them (whole-repo rg: no other
# caller; the member's `_cat_fit` / `_given_state` run the same programs).


# ---------------------------------------------------------------- fitted category record
# Lane pyout-w5-L6: the record (`_category_record`, `_category_build`, `_category_same`, `_category_freeze`,
# `_CAT_SLOT`) moved unchanged, with its rationale, to bindings/prep_encode_cats_unpack.mojo.


def _cat_block(mut p: EncProg, record: PythonObject, sizes: Bool) raises -> CatBlock:
    """UNPACK of a category record (`_category_record`) for a typed stage
    builder: its (d, kmax) block and, with `sizes`, its per-column size
    words become owners of this program."""
    # Audit lane A6g: restored unchanged (669693896f^) for mutual_info's door route (`_mutual_info_door`).
    var words = Int(py=record[6])
    var block = p.own(record[2], words)
    var count = max(len(record[4]), 1)
    return CatBlock(block, words, Int(py=record[3]), p.own(record[5], count) if sizes else NONE, count if sizes else 0)


# Lane pyout-w5-L6: `_group_lists` and `_record_sizes` moved unchanged to bindings/prep_encode_cats_unpack.mojo
# (`encode_group_lists`; `_record_sizes` imported back); `_record_column` and `_record_last_is_nan` are deleted with
# the encoders' door programs (their fits run in the Prep member, core/prep_member.mojo `_fit_encoder`).


# ---------------------------------------------------------------- infrequent categories
# Lane pyout-w5-L6: `_check_infrequent_params` (with `_integral`, `_is_bool`, `_cmp`) moved unchanged to
# bindings/prep_encode_cats_unpack.mojo (imported back).


# Lane pyout-w5-L6 (wave 5b): OrdinalEncoder's and OneHotEncoder's door programs are deleted (whole-repo rg: no
# other caller; recoverable at 9c992b02ff): `_fit_infrequent`, `_num_text`, `_auto_run`, `_auto_fit`,
# `_ordinal_fit`, `_ordinal_transform`, `_ordinal_inverse`, `_grouped_sizes`, `_set_drop_idx`, `_onehot_drops`,
# `_onehot_widths`, `_onehot_widths_of`, `_onehot_fit`, `_onehot_transform`, `_onehot_inverse`, `_bad_rows`. The
# encoders are the public adapter providers/python/prep_encoder_public_door.mojo over the Prep member kinds 10 / 11
# (core/prep_member.mojo `_fit_encoder`, `_transform_ordinal`, `_inverse_ordinal`, `_transform_onehot`,
# `_inverse_onehot`: the same typed stage builders, programs and arenas); `_onehot_caller_location` and the
# warning moved there, `_onehot_drops` and `_num_text` too.


# ---------------------------------------------------------------- TargetEncoder
# Lane pyout-w5-L6 (wave 5b): TargetEncoder is the public adapter providers/python/prep_target_public_door.mojo over
# the Prep member kind 12 (core/prep_member.mojo `_fit_target`, `_transform_target`: the same typed builders,
# programs and arenas). Deleted here (whole-repo rg: no other caller; recoverable at this commit's parent):
# `_target_transform`, `_all_integral` (the member's `_target_integral`), `_target_info` (split around that test:
# bindings/prep_target_unpack.mojo `target_y_admit` / `target_y_finish`), `_target_run`, `_target_fit`,
# `_target_fit_transform`; moved unchanged to that leaf: `_target_scratch` (`prep_target_scratch`), `TargetInfo`,
# `_view_or_none`, `_v_type`, `_v_size`, `_v_addr`, `_numeric_dtype`, `_is_vector`, `_flat_copy`, `_f32_target`,
# `_class_target`, `_target_check` (imported back). `IndexI64` and `_target_splitter_folds` (a user splitter's
# folds, read at the boundary) stay here.


# ---------------------------------------------------------------- SplineTransformer
# Lane pyout-w5-L6: `_spline_fit` (the knots program, fused with the apply for fit_transform) and `_no_nan` moved
# into the Prep member (core/prep_member.mojo `_fit_spline`, `_spline_no_nan_at`); SplineTransformer's public door
# is providers/python/prep_spline_public_door.mojo `spline_public_fit` (fit and the fused fit_transform).


# ---------------------------------------------------------------- TargetEncoder fit


# Lane pyout-w5-L6 (dead-door sweep): `_put_codes` had no caller in the repository (whole-repo rg: its definition
# only, since the TargetEncoder door split 0f6c194a60); deleted with its `cat_i2f_stage` import.


struct IndexI64(Copyable, Movable):
    """`_buffer.as_index_i64(values)`: the int64 words of a user index list
    (`array('q', values)`, in C) or of a numeric buffer (its own int64 words,
    else the native `astype('<i8')` cast), with the owner kept alive."""
    var keep: PythonObject
    var addr: Int
    var size: Int

    def __init__(out self, values: PythonObject, name: String, context: PythonObject) raises:
        var b = builtin_types()
        var cls = py_type(values)
        if cls is b[].t_list or cls is b[].t_tuple or cls is b[].t_range:
            var store = py_call(native_loaded_module("array").array, "q", values)
            self.keep = store
            self.size = len(store)
            self.addr = Int(py=py_call(store.buffer_info)[0])
            return
        # The one integer admission (lane a1b: was labels_view + labels_cast).
        var out = admit_ids(values, name, context)
        self.keep = out
        self.addr = labels_address(out)
        self.size = Int(py=out.size)


def _target_splitter_folds(model: PythonObject, x: PythonObject, y: PythonObject, n: Int,
                           context: PythonObject) raises -> PythonObject:
    """`TargetEncoder._splitter_folds`: (row -> fold int32 Array, n_splits)
    from a user cv splitter (`cv.split(X, y)`) or (train, test) iterable: the
    test folds cover every row exactly once, and each fold's training rows
    are every other row."""
    var b = native_loaded_module("builtins")
    var cv = py_fields(model)["cv"]
    # Only data and native splitters cross: a list or tuple of (train, test)
    # index arrays, or a mojolearn splitter, whose folds come from the
    # model-selection owner's `family_msel_split` operation directly (the
    # operation its Python `split` calls; that method is not called). Any
    # other splitter or iterable is user Python code and is refused by name.
    var cls = py_type(cv)
    var splits = PythonObject(None)
    if cls is b.list or cls is b.tuple:
        splits = py_call(b.list, cv)
    elif String(py_call(b.getattr, cls, "__module__", "")).startswith("mojolearn.") and Bool(py=py_call(b.hasattr, cv, "split")):
        splits = py_call(b.list, prep_native_split(cv, x, y, context))
    else:
        raise Error("TypeError: mojolearn: TargetEncoder cv must be an integer, a mojolearn splitter or a list of "
                    + "(train, test) index arrays; got " + String(py_call(b.getattr, cls, "__name__")))
    var cover = String("mojolearn: Validation indices from `cv` must cover each sample index exactly once "
                       + "with no overlap. Pass a splitter with non-overlapping validation folds as `cv`.")
    var F = len(splits)
    if F < 1:
        raise Error(cover)
    var fold = admitted_vector(n, "<i4", context)
    target_fold_table_clear(labels_address(fold), n)  # lane L6g: the row loop is RUN (prep_encode_target_run)
    var trains = List[IndexI64]()
    for k in range(F):  # api-bound-loop: over the folds the user's cv splitter yielded (public type: iterable of (train, test) pairs); one tuple unpack and one native index read per fold
        var pair = py_call(b.tuple, splits[k])
        if len(pair) > 2:
            raise Error("too many values to unpack (expected 2)")
        if len(pair) < 2:
            raise Error("not enough values to unpack (expected 2, got " + String(len(pair)) + ")")
        var te = IndexI64(pair[1], "test", context)
        if assign_fold_i64(te.addr, te.size, n, Int32(k), labels_address(fold)) != 0:
            raise Error(cover)
        _ = te^
        trains.append(IndexI64(pair[0], "train", context))
    var sizes = target_fold_sizes(labels_address(fold), n, F)  # lane L6g: the row loop is RUN
    _ = fold  # the table lives past the native read above
    if len(sizes) == 0:
        raise Error(cover)
    for k in range(F):  # cpu-route: user cv splitter train index lists, one per fold
        # One body per check (lane sab-gpu-missed, 2026-11-23): the core `check_indices_i64` (all in [0, n) and
        # distinct) and `count_fold_hits_i64` (none in fold k), which the door's own copies restated, so the
        # coverage arms on core/hotpath_impl*.mojo reach TargetEncoder's user folds again.
        if trains[k].size != n - sizes[k] or (trains[k].size > 0 and (
                check_indices_i64(trains[k].addr, trains[k].size, n) != 0
                or count_fold_hits_i64(trains[k].addr, trains[k].size, labels_address(fold), n, Int32(k)) != 0)):
            raise Error("NotImplementedError: mojolearn: TargetEncoder cv folds whose training rows are not every "
                        + "row outside the test fold are not implemented")
    _ = trains^
    return Python.tuple(fold, F)


# ---------------------------------------------------------------- SelectKBest
# Lane pyout-w5-L6: SelectKBest's fit (`_select_fit`, with its `_score_words` and `_topk_from`) moved into the Select
# member (core/select_member.mojo kind 1: `_fit_kbest`, `_fit_kbest_mi`); its public door is
# providers/python/select_public_door.mojo `kbest_public_fit`. Lane L6g: `prep_encode_scores_call` runs the public
# score functions' requests on that member (its `_kbest_stage`, SELECT_KBEST_SCORE_COUNT). Audit lane A6g (item 4a):
# where the image publishes no Select member the door's own route runs (`_scores_door`), so `_scores_classif` /
# `_pearson` are restored UNCHANGED from cb62c49e78^ as that route.
def _scores_classif(mut p: EncProg, values: PythonObject, y: PythonObject, chi: Bool, mode: PythonObject,
                    entries: PythonObject, context: PythonObject) raises -> ScorePlan:
    """`_scores_classif`: UNPACK (the label input step's class codes, the
    image's family word as three Bool fields, X and the codes as owners),
    then the typed stages (bindings/prep_encode_select_run.mojo
    `score_classif_stage`). The plan's `extra`: chi2's negative-minimum count word."""
    var n = Int(py=values[3])
    var d = Int(py=values[4])
    var labels = classical_encode_labels(y, context)
    if labels.n != n:
        raise Error("mojolearn: X and y have different numbers of rows")
    var fam = _fam(mode, entries)
    var x = p.own_x(values)
    var count = Int(py=labels.codes.size)
    var codes = p.own(labels.codes, count)
    var request = ScoreClassif(n, d, x, codes, count, len(labels.classes), chi, (fam & IDN_STATS_BLOCKED) != 0,
                               (fam & IDN_CLASS_ONEPASS) != 0, (fam & IDN_SELECT_BLOCKED) != 0)
    return score_classif_stage(p.prog, request)


def _pearson(mut p: EncProg, values: PythonObject, y: PythonObject, mode: PythonObject, entries: PythonObject,
             context: PythonObject, center: Bool = True, force_finite: Bool = True) raises -> ScorePlan:
    """`_pearson(X, y, center, force_finite)`: UNPACK (the admitted float32
    y, the image's family word as a Bool field, X and y as owners), then the
    typed stages (`score_pearson_stage`). The plan's `extra`: the correlations."""
    var n = Int(py=values[3])
    var d = Int(py=values[4])
    var target = admit_f32(y, 1, "y", context, finite=False)
    if target.rows != n:
        raise Error("mojolearn: X and y have different numbers of rows")
    # fb-boost-copy (2026-11-17): the program reads the admitted C-order
    # float32 y in place (its owner is held for the run); it was copied
    # into a zero-filled vector per f_regression call (O(n)).
    var x = p.own_x(values)
    var held = p.own(target.array, n)
    var request = ScorePearson(n, d, x, held, center, force_finite, (_fam(mode, entries) & IDN_SELECT_BLOCKED) != 0)
    var plan = score_pearson_stage(p.prog, request)
    _ = target^
    return plan^


def _scores_door(operation: String, args: PythonObject, mode: PythonObject, entries: PythonObject,
                 context: PythonObject) raises -> PythonObject:
    """Audit lane A6g (item 4a): `prep_encode_scores_call`'s body at cb62c49e78^ after its selection, UNCHANGED:
    the route of an image that publishes no Select member (`prep_function_route` False), where the function ran
    before the member conversion."""
    var values = xprep_values(args[0], entries, context)
    var d = Int(py=values[4])
    var p = EncProg()
    var result = PythonObject(None)
    if operation == "f_classif" or operation == "chi2":
        var chi = operation == "chi2"
        var plan = _scores_classif(p, values, args[1], chi, mode, entries, context)
        var ran = p.run(entries, context)
        if chi and _word(ran, plan.extra) != 0:
            # the device's count of negative column minima (one word)
            raise Error("mojolearn: Input X must be non-negative.")
        result = Python.tuple(_take1(ran, plan.scores, d, context), _take1(ran, plan.pvalues, d, context))
    else:
        var plan = _pearson(p, values, args[1], mode, entries, context, _truth(args[2]), _truth(args[3]))
        var ran = p.run(entries, context)
        if operation == "r_regression":
            result = _take1(ran, plan.extra, d, context)
        else:
            result = Python.tuple(_take1(ran, plan.scores, d, context), _take1(ran, plan.pvalues, d, context))
    _ = values^
    return result


def prep_encode_scores_call(operation: String, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """f_classif(X, y), chi2(X, y), f_regression(X, y, center, force_finite)
    and r_regression(X, y, center, force_finite): `_scores_classif` /
    `_pearson`'s one program, the scores (and p-values) as float32 Arrays."""
    # Lane L6g (pyout-w6-FW): the program, its run and the chi2 refusal are the Select member's SelectKBest scoring
    # (core/select_member.mojo `_fit_kbest` over `_kbest_stage`: the same `score_classif_stage` /
    # `score_pearson_stage` request, X owner 0, y owner 1, run in this door's storage under SELECT_SCORES_IN_ARENA,
    # as `run_caps` ran it), with every column kept (no top-k stage) and f_regression / r_regression's center and
    # force_finite as words [7] / [8] (SELECT_KBEST_SCORE_COUNT). UNPACK and PACK stay here, in the door's order:
    # the selection, X, (center, force_finite), y and its row check, the image's family word; the scores (and
    # p-values) taken from the storage as `_take1` took them. The state is made and freed in this call.
    var mode = _default_mode(context)
    var entries = _entries(mode, context)
    # Audit lane A6g (item 4a): the route, once per call before any row is read: the Select member of the x_prep
    # transport's own tier and vendor (no scaler table read), else the door's route where the image publishes none.
    var owner = MemberOwner()
    owner.plan.family = MEMBER_FAMILY_SELECT
    owner.plan.kind = SELECT_KIND_KBEST
    if not prep_function_route(entries, owner, MEMBER_FAMILY_SELECT):
        return _scores_door(operation, args, mode, entries, context)
    var values = xprep_values(args[0], entries, context)
    var x = prep_record_x(values)
    var n = x.rows
    var d = x.cols
    var classif = operation == "f_classif" or operation == "chi2"
    var words = List[Float64](length=SELECT_KBEST_SCORE_COUNT, fill=0.0)
    words[0] = Float64(SELECT_KIND_KBEST)
    words[5] = 1.0  # every column kept: the scores only
    words[7] = 1.0
    words[8] = 1.0
    var y_owner = PythonObject(None)
    var y_view = MemberMatrix()
    var classes = 0
    if classif:
        words[1] = Float64(SELECT_SCORE_CHI2 if operation == "chi2" else SELECT_SCORE_F_CLASSIF)
        var labels = classical_encode_labels(args[1], context)
        if labels.n != n:
            raise Error("mojolearn: X and y have different numbers of rows")
        y_owner = labels.codes
        y_view = MemberMatrix(Int(py=classical_address(y_owner)), n, 1, MEMBER_I32)
        classes = len(labels.classes)
    else:
        words[1] = Float64(SELECT_SCORE_R_REGRESSION if operation == "r_regression" else SELECT_SCORE_F_REGRESSION)
        words[7] = 1.0 if _truth(args[2]) else 0.0
        words[8] = 1.0 if _truth(args[3]) else 0.0
        var target = admit_f32(args[1], 1, "y", context, finite=False)
        if target.rows != n:
            raise Error("mojolearn: X and y have different numbers of rows")
        y_view = MemberMatrix(target.address, n, 1)
        y_owner = target.array
    words[3] = Float64(_fam(mode, entries))
    words[4] = 1.0 if xprep_r3("work") else 0.0
    owner.plan.params = words^
    owner.plan.classes = classes
    var arena_words = max(select_kbest_dst_words(n, d, owner.plan.params, classes, owner.plan.route.flags), 1)
    var storage = xprep_storage(arena_words, context)
    var call = member_new(owner.plan)
    var scores_at = -1
    var pvalues_at = -1
    try:
        call.y = y_view
        call.classes = classes
        call.dst = MemberMatrix(Int(py=storage[1]), 1, arena_words)
        call.flags |= SELECT_SCORES_IN_ARENA
        if x.row_index.rows > 0:
            call.flags |= SELECT_Y_OF_ROWS  # X is a fold of a device-resident base: y is the fold's own targets
        call.value = -1.0
        # y offered as its pin inside a scope: the door's EncProg owned it and its run kept it resident
        prep_member_call_pinned(owner.plan, call, MEMBER_OP_FIT, x.x, x.row_index, x.record[1], y_owner,
                                PythonObject(None), context)
        scores_at = Int(call.value)
        pvalues_at = call.out_cols
    finally:
        member_free(owner.plan, call)
    _ = y_owner  # the targets live past the run
    var out = context["output_context"]
    var result = PythonObject(None)
    if operation == "r_regression":
        result = xprep_take(storage[0], scores_at, d, 0, out)
    else:
        result = Python.tuple(xprep_take(storage[0], scores_at, d, 0, out), xprep_take(storage[0], pvalues_at, d, 0, out))
    _ = storage  # the scoring arena lives past the takes above (a large view pins it, as the door's)
    _ = x^
    _ = values^
    return result


# ---------------------------------------------------------------- the door
def _kind(model: PythonObject, context: PythonObject) raises -> String:
    # The admitted class this model is (or subclasses), by its MRO. The
    # model's own class is the MRO's first row: an exact public class is
    # answered by that one lookup, without the MRO read (perf2-prep).
    var kinds = context["prep_encode_kinds"]
    var own = py_get(kinds, py_type(model))
    if own is not None:
        return String(own)
    var b = builtin_types()
    var mro = py_call(b[].t_type.__dict__["__mro__"].__get__, py_type(model))
    for k in range(len(mro)):  # driver-loop: over the model class's MRO
        var kind = py_get(kinds, mro[k])
        if kind is not None:
            return String(kind)
    raise Error("TypeError: the native encode owner does not serve this class")


def _fit_weights(model: PythonObject, args: PythonObject, operation: String) raises -> PythonObject:
    """The fit's sample_weight: fit(X, y, sample_weight); fit_transform(X,
    y, fit_params) passes the keywords the Python fit would have taken."""
    if operation == "fit":
        return args[2] if len(args) > 2 else PythonObject(None)
    var params = args[2]
    var b = builtin_types()
    if py_type(params) is not b[].t_dict:
        raise Error("TypeError: native fit keywords require an exact dictionary")
    var string_type = b[].t_str
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var weights = Optional[PythonObject]()
    ref cpy = Python().cpython()
    var position = 0
    var raw_key = PyObjectPtr()
    var raw_value = PyObjectPtr()
    # PyDict_Next in main's compiled form (causal_model_config.mojo); the dict
    # holds at most a few fit keywords, so the lookup per call is negligible.
    for i in range(len(params)):  # driver-loop: native keyword insertion order, without iterator/list dispatch
        if cpy.lib.get_function[Int32]("PyDict_Next")(params._obj_ptr, MutPointer(to=position), MutPointer(to=raw_key), MutPointer(to=raw_value)) == 0:
            break
        var key = PythonObject(from_owned=cpy.Py_NewRef(raw_key))
        # Check before String/repr: a supplied name subclass must not invoke
        # its conversion hooks merely to report an unexpected fit keyword.
        if py_type(key) is not string_type:
            raise Error("TypeError: native fit keyword names must be exact strings")
        if String(key) == "sample_weight":
            weights = PythonObject(from_owned=cpy.Py_NewRef(raw_value))
        else:
            raise Error("TypeError: " + _name(model) + ".fit() got an unexpected keyword argument " + _repr(key))
    _ = params  # owns borrowed values through their final NewRef
    return py_or_none(weights)


def _no_fit_params(model: PythonObject, args: PythonObject) raises:
    # fit(X, y=None) takes no keywords: fit_transform's refuse them as fit would.
    var params = args[2]
    var b = builtin_types()
    if py_type(params) is not b[].t_dict:
        raise Error("TypeError: native fit keywords require an exact dictionary")
    ref cpy = Python().cpython()
    var position = 0
    var raw_key = PyObjectPtr()
    var raw_value = PyObjectPtr()
    # Only the first keyword can be consumed: any keyword refuses. Native
    # iteration reads no value and invokes no mapping/key protocol hooks.
    if cpy.lib.get_function[Int32]("PyDict_Next")(
            params._obj_ptr, MutPointer(to=position), MutPointer(to=raw_key), MutPointer(to=raw_value)) != 0:
        var key = PythonObject(from_owned=cpy.Py_NewRef(raw_key))
        _ = params
        if py_type(key) is not b[].t_str:
            raise Error("TypeError: native fit keyword names must be exact strings")
        raise Error("TypeError: " + _name(model) + ".fit() got an unexpected keyword argument " + _repr(key))


def _precheck(model: PythonObject, kind: String, context: PythonObject) raises:
    """The parameter refusals the Python fit raised before converting X."""
    var fields = py_fields(model)
    if kind == "simple_imputer":
        var strategy = fields["strategy"]
        var name = String(strategy) if _is_str(strategy) else String("")
        if name != "mean" and name != "median" and name != "most_frequent" and name != "constant":
            raise Error("mojolearn: SimpleImputer strategy " + _repr(strategy) + " is not valid")
        if name == "constant" and fields["fill_value"] is not None and not _real_like(fields["fill_value"], context):
            raise Error("TypeError: mojolearn: SimpleImputer fill_value must be numeric")
    elif kind == "ordinal":
        _ = _check_infrequent_params(fields, context)
        var handle = fields["handle_unknown"]
        if not (_is_str(handle) and (String(handle) == "error" or String(handle) == "use_encoded_value")):
            raise Error("mojolearn: invalid handle_unknown " + _repr(handle))
        if _is_str(handle) and String(handle) == "use_encoded_value" and not _real_like(fields["unknown_value"], context):
            raise Error("TypeError: mojolearn: unknown_value must be a number when handle_unknown='use_encoded_value'")
        if not _real_like(fields["encoded_missing_value"], context):
            raise Error("TypeError: mojolearn: encoded_missing_value must be a number (or NaN)")
    elif kind == "onehot":
        _ = _check_infrequent_params(fields, context)
        var handle = fields["handle_unknown"]
        var text = String(handle) if _is_str(handle) else String("")
        if text != "error" and text != "ignore" and text != "infrequent_if_exist" and text != "warn":
            raise Error("mojolearn: OneHotEncoder handle_unknown=" + _repr(handle) + " is not valid")
        var drop = fields["drop"]
        if _is_str(drop) and String(drop) != "first" and String(drop) != "if_binary":
            raise Error("mojolearn: OneHotEncoder drop must be None, 'first', 'if_binary' or one category "
                        + "per feature")
    elif kind == "spline":
        _spline_checks(fields)
    elif kind == "kbins":
        var encode = fields["encode"]
        var text = String(encode) if _is_str(encode) else String("")
        if text != "onehot" and text != "onehot-dense" and text != "ordinal":
            raise Error("mojolearn: invalid encode " + _repr(encode))
        _ = _kbins_strategy(fields)


def _fit(model: PythonObject, kind: String, values: PythonObject, weights: PythonObject,
         context: PythonObject) raises:
    # The fit. Lane pyout-w5-L6: OrdinalEncoder / OneHotEncoder (and their C08 fit_transform) are served by
    # `_encode_dispatch` through their public adapter, never here.
    if kind == "simple_imputer":
        # Lane pyout-w4g-L6: the public adapter over the Prep member (kind 7) on the view hold
        # (providers/python/prep_imputer_public_door.mojo); the door's imputer programs moved into the member.
        imputer_public_fit(model, values, context)
    elif kind == "kbins":
        # Lane pyout-w4h-L6: the public adapter over the Prep member (kind 8) on the view hold
        # (providers/python/prep_kbins_public_door.mojo); the door's kbins fit and transform programs moved into the member.
        kbins_public_fit(model, values, weights, context)
    elif kind == "spline":
        # Lane pyout-w4i-L6: the public adapter over the Prep member (kind 9) on the view hold
        # (providers/python/prep_spline_public_door.mojo); lane pyout-w5-L6: the fused fit_transform too.
        _ = spline_public_fit(model, values, weights, context, False)
    else:
        raise Error("TypeError: the native encode owner does not fit this class")


def _transform(model: PythonObject, kind: String, values: PythonObject, context: PythonObject) raises -> PythonObject:
    if kind == "simple_imputer":
        return imputer_public_transform(model, values, context)
    if kind == "kbins":
        return kbins_public_transform(model, values, context)
    if kind == "ordinal":
        # Lane pyout-w5-L6: the public adapter over the Prep member (kind 10) on the category record hold
        # (providers/python/prep_encoder_public_door.mojo; its `_check_width` first, as here before).
        return encoder_public_transform(model, PREP_KIND_ORDINAL, values, context)
    if kind == "onehot":
        # Lane pyout-w5-L6: the public adapter over the Prep member (kind 11), as OrdinalEncoder's.
        return encoder_public_transform(model, PREP_KIND_ONEHOT, values, context)
    if kind == "target":
        # Lane pyout-w5-L6 (wave 5b): the public adapter over the Prep member kind 12.
        return target_public_transform(model, values, context)
    if kind == "spline":
        return spline_public_transform(model, values, context)
    raise Error("TypeError: the native encode owner does not transform this class")


def _encode_dispatch(model: PythonObject, kind: String, operation: String, args: PythonObject,
                     context: PythonObject) raises -> PythonObject:
    var result = PythonObject(None)
    if (operation == "fit" or operation == "fit_transform") and kind == "target":
        # TargetEncoder: fit(X, y); fit_transform(X, y, splits or None). Lane pyout-w5-L6 (wave 5b): the public
        # adapter over the Prep member kind 12 (providers/python/prep_target_public_door.mojo); the door's
        # `_target_run` programs moved into the member. The parameter check, X's admission and a user splitter's
        # folds stay here, in their order.
        _target_check(py_fields(model), context)
        var entries = scaler_entries(model, _default_mode(context), context)
        var values = xprep_values(args[0], entries, context)
        if operation == "fit":
            result = target_public_fit(model, values, args[1], PythonObject(None), entries, context, False)
        else:
            # fit_transform(X, y, None): a cv that is neither None nor an
            # integer is a user splitter, its folds read here once
            var cv = py_fields(model)["cv"]
            var splits = PythonObject(None)
            # numbers.Integral by exact type (_int_like), never the ABC's
            # Python __instancecheck__ (census d95f805cce: 2 frames per call).
            if cv is not None and not _int_like(cv, context):
                splits = _target_splitter_folds(model, args[0], args[1], Int(py=values[3]), context)
            result = target_public_fit(model, values, args[1], splits, entries, context, True)
        _ = values^
        _ = entries
    elif (operation == "fit" or operation == "fit_transform") and kind == "select_kbest":
        # SelectKBest: fit(X, y); fit_transform(X, y) keeps the support's columns. Lane pyout-w5-L6: the public
        # adapter over the Select member kind 1 (providers/python/select_public_door.mojo); the door's `_select_fit`
        # and its fit_transform gather moved into the member. The selection X was admitted on is handed in.
        var entries = scaler_entries(model, _default_mode(context), context)
        var values = xprep_values(args[0], entries, context)
        result = kbest_public_fit(model, values, args[1], entries, context, operation == "fit_transform")
        _ = values^
        _ = entries
    elif operation == "fit" or operation == "fit_transform":
        var weights = PythonObject(None)
        if kind == "kbins":
            weights = _fit_weights(model, args, operation)
        elif kind == "spline":
            # fit(X, y, sample_weight) and fit_transform(X, y, sample_weight)
            weights = args[2]
        elif operation == "fit_transform":
            _no_fit_params(model, args)
        _precheck(model, kind, context)
        var mode = _default_mode(context)
        var entries = scaler_entries(model, mode, context)
        var values = xprep_values(args[0], entries, context)
        var fields = py_fields(model)
        var fused = False
        if kind == "spline" and operation == "fit_transform":
            # with x_prep_spline_fused one program fits and applies; 'error'
            # extrapolation and order 'F' keep fit + transform
            var extrap = fields["extrapolation"]
            var order = fields["order"]
            fused = not (_is_str(extrap) and String(extrap) == "error") and _is_str(order) and String(order) == "C" and _spline_fused(mode, entries)
        var encoder = kind == "ordinal" or kind == "onehot"
        if fused:
            # Lane pyout-w5-L6: the fused program on the Prep member (kind 9) in the door's arena.
            result = spline_public_fit(model, values, weights, context, True)
        elif encoder:
            # Lane pyout-w5-L6: OrdinalEncoder / OneHotEncoder fit and fit_transform (the C08 route among them: the
            # fit's codes are the transform's, OneHotEncoder bit 2, OrdinalEncoder bit 4, categories='auto') are the
            # public adapter over the Prep member kinds 10 / 11 (providers/python/prep_encoder_public_door.mojo), on
            # this image selection; it returns the model, or the encoded rows of fit_transform.
            result = encoder_public_fit(model, PREP_KIND_ORDINAL if kind == "ordinal" else PREP_KIND_ONEHOT, values,
                                        entries, context, operation == "fit_transform")
        else:
            _fit(model, kind, values, weights, context)
            result = model
        if operation == "fit_transform" and not fused and not encoder:
            # The X converted for the fit is the transform's input.
            result = _transform(model, kind, values, context)
        _ = values^
        _ = entries
    elif operation == "transform" or operation == "inverse_transform":
        _fitted(model)
        var values = xprep_values(args[0], scaler_entries(model, py_fields(model)["numeric_mode_"], context), context)
        if operation == "transform":
            result = _transform(model, kind, values, context)
        elif kind == "kbins":
            result = kbins_public_inverse(model, values, context)
        elif kind == "ordinal":
            # Lane pyout-w5-L6: the public adapter over the Prep member (kind 10).
            result = encoder_public_inverse(model, PREP_KIND_ORDINAL, values, context)
        elif kind == "onehot":
            # Lane pyout-w5-L6: the public adapter over the Prep member (kind 11).
            result = encoder_public_inverse(model, PREP_KIND_ONEHOT, values, context)
        else:
            raise Error("TypeError: the native encode owner does not invert this class")
        _ = values^
    elif operation == "numeric_mode_used":
        # `numeric_mode_used()` (lane mode-readback-2): the tier word of the
        # x_prep image of this estimator's route (`context` is the route's
        # context the door already resolved), the image `vendor_used` reads.
        # Tested after every older operation: none of them pays it.
        result = prep_context_numeric_mode_used(model, context, context["prep_builtins"].str)
    else:
        raise Error("unknown native encode prep operation")
    return result


def prep_encode_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var model = call[0]
        var operation = String(call[1])
        var args = call[2]
        var root = call[3]
        var kind = _kind(model, root)
        # The connected context of this estimator's device route (one record
        # read and one pointer compare; the route is resolved once per
        # estimator, bindings/prep_owner_route_unpack.mojo). No operation
        # below reads or compares `device`.
        var context = prep_route_context(model, root)
        classical_connect_numpy(context)
        # The public fit/transform methods run the former `_mode` wrappers'
        # lifecycle (bindings/public_lifecycle_owner.mojo) around the owner.
        if not (operation == "fit" or operation == "fit_transform" or operation == "transform"
                or operation == "inverse_transform"):
            if operation == "vendor_used":
                # the image of this estimator's device route, read back
                return prep_route_vendor_used(model, root).steal_data()
            return _encode_dispatch(model, kind, operation, args, context).steal_data()
        var depth = lifecycle_begin(model, operation, args[0], True, False, True, context)
        var result = PythonObject(None)
        try:
            if kind == "target" and depth == 0 and (operation == "fit" or operation == "fit_transform") and args[1] is None:
                # TargetEncoder's target tag `required` (`_sk_validate._check_y`).
                raise Error(classical_estimator_name(model) + " requires y to be passed, but the target y is None.")
            result = _encode_dispatch(model, kind, operation, args, context)
        finally:
            lifecycle_end(model, operation, depth)
        lifecycle_complete(model, operation, args[0], False, context)
        return lifecycle_result(model, operation, result, "", context).steal_data()
    except error:
        if String(error).startswith("UserWarning:"):
            # an "error" warning filter on the unknown-category warning
            return raise_python_exception(error_without_class(error, "UserWarning"), ExceptionType("PyExc_UserWarning"))
        return native_error_raise(error, ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_ATTRIBUTE | ERR_IMPORT | ERR_RUNTIME)
