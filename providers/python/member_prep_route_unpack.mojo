# SPDX-License-Identifier: Apache-2.0
"""The Prep member's route admission and the Binarizer / Normalizer admission and import, shared by the member
boundary (providers/python/member_prep_boundary_door.mojo, which imports these back under its old names) and the
public adapters the stateless door calls (providers/python/prep_binarizer_public_door.mojo). Moved unchanged from
the boundary (lane pyout-w4d-L6; PolynomialFeatures' admission, lane pyout-w4f-L6). A leaf: it imports no preprocessing door (prep_stateless_native_door,
prep_encode_native_door, prep_scprep_native_door) and not the boundary, so the stateless door's adapters import it
without a module cycle (AGENTS.md part 6)."""
from std.python import PythonObject
from bindings.py_scalars import builtin_types
from bindings.member_owner_unpack import MemberOwner
from bindings.py_balanced import py_get, py_type, py_contains
from bindings.prep_stateless_route_unpack import stateless_entries, stateless_caps
from bindings.prep_normalizer_lifecycle_unpack import _normalizer_norm as normalizer_norm
from bindings.x_prep_native_owner_run import XprepCaps
from bindings.x_prep_native_owner_door import xprep_caps
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.entry_table import entry_ref_mode, entry_ref_vendor
from bindings.prep_stateless_words_unpack import _degrees as poly_degrees
from bindings.prep_stateless_words_unpack import (
    _repr as stateless_repr, _fam as stateless_fam, _pt_flags as stateless_pt_flags, quantile_subsample_rows,
)
from bindings.scaler_door_unpack import _input as scaler_input
from bindings.x_prep_native_owner_run import xprep_r3
from bindings.scaler_lifecycle_native_door import scaler_entries
from bindings.prep_encode_imputer_run import IMP_MEAN, IMP_MEDIAN, IMP_MOST_FREQUENT, IMP_CONSTANT
from bindings.prep_encode_words_unpack import (
    IDN_STATS_BLOCKED, enc_caps, _is_str as enc_is_str, _real_like as enc_real_like, _missing_mark as enc_missing_mark,
    _qselect as enc_qselect, _float as enc_float, _truth as enc_truth,
)
from bindings.py_balanced import py_call
from bindings.py_typed_call import py_call_typed
from bindings.prep_stateless_words_unpack import _int_like as stateless_int_like
from bindings.prep_encode_words_unpack import _kbins_strategy as enc_kbins_strategy, kbins_sample_words as enc_kbins_sample
from bindings.prep_encode_words_unpack import (
    _spline_checks as enc_spline_checks, _extrapolation as enc_extrapolation, _spline_fused as enc_spline_fused,
    _knot_rows as enc_knot_rows, _f32 as enc_f32,
)
from bindings.p3_prep_fitted_unpack import prep_fitted_vector
from bindings.classical_arrays_door import classical_address
from bindings.prep_encode_cats_unpack import (
    _check_infrequent_params as enc_check_infrequent, _fast_unique as enc_fast_unique, _cls2_cat as enc_cls2_cat,
    _c08_route as enc_c08_route, _category_record as enc_category_record, _index_list as enc_index_list,
    encode_drop_word, encode_given_words as enc_given_words, encode_min_frequency as enc_min_frequency,
    encode_drop_given,
)
from bindings.prep_encode_cats_run import CAT_FIT_UNIQUE, CAT_FIT_SCAN, CAT_FIT_PACK_SORT, CAT_FIT_PACK_PRESENT
from bindings.prep_encode_onehot_run import OH_DROP_GIVEN
from core.prep_member import (
    PREP_KIND_ORDINAL, PREP_ORDINAL_PARAM_COUNT, PREP_KIND_ONEHOT, PREP_ONEHOT_PARAM_COUNT, PREP_ONEHOT_ERROR,
    PREP_ONEHOT_IGNORE, PREP_ONEHOT_INFREQUENT, PREP_ONEHOT_WARN, PREP_ENC_TAIL_ORDINAL, PREP_ENC_TAIL_ONEHOT,
    PREP_BLOCK_GROUPS, PREP_BLOCK_INFREQUENT, PREP_KIND_TARGET, PREP_TARGET_PARAM_COUNT, PREP_ENC_TAIL_TARGET,
    PREP_BLOCK_DROP_IDX,
)
from bindings.prep_target_unpack import prep_target_scratch
from core.prep_member import (
    PREP_KIND_BINARIZER, PREP_STATELESS_PARAM_COUNT, PREP_KIND_POLYNOMIAL, PREP_POLY_PARAM_COUNT,
    PREP_BLOCK_POLY_INDEX, PREP_BLOCK_POLY_START,
    PREP_KIND_QUANTILE, PREP_QUANTILE_PARAM_COUNT, PREP_KIND_POWER, PREP_POWER_PARAM_COUNT,
    PREP_BLOCK_CENTER, PREP_BLOCK_SCALE, PREP_BLOCK_EXTRA, PREP_BLOCK_ANCHOR, PREP_BLOCK_ANCHOR_KIND,
    PREP_KIND_IMPUTER, PREP_IMPUTER_PARAM_COUNT,
    PREP_KIND_KBINS, PREP_KBINS_HEADER, PREP_KBINS_ONEHOT, PREP_KBINS_ONEHOT_DENSE, PREP_KBINS_ORDINAL,
    PREP_KIND_SPLINE, PREP_SPLINE_HEADER,
)
from core.prep_x_record import (
    PREP_ROUTE_OUT, PREP_ROUTE_SCRATCH, PREP_ROUTE_RANGES, PREP_ROUTE_DEV_PUT, PREP_ROUTE_TAKE_ROWS,
)
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS,
    MEMBER_IMPORT_DONE, MEMBER_F64, member_resolve_family, MemberRef, MEMBER_OP_CAPABILITIES,
)
from core.member_families import MEMBER_FAMILY_PREP, MEMBER_FAMILY_SELECT, MEMBER_OPERATION_COUNT
from core.entry_table import EntryRef, entry_ref_word
from core.native_descriptor_abi import NativeDescriptorCall
from core.prep_member import prep_member_v2
from core.select_member import select_member_v2


def prep_member_resolve(family: Int, route: DeviceRoute) raises -> MemberRef:
    """Wave 7b PREP-IMG (doubt 1, option (b)): the Prep or Select member entry of `route` for a public class's door.
    The member table first (`member_resolve_family`, unchanged: on a hit this is that call and nothing else). Where
    the table has no entry for the route's tier and vendor (`provider is not published`: the preprocessing image of
    that tier is not loaded in this process, `device='cpu'` beside a GPU set, or a set that ships none), the member
    compiled into THIS image (core/prep_member.mojo `prep_member_v2`, core/select_member.mojo `select_member_v2`):
    the same source, the same programs, run over the route's x_prep transport entry (`route.second`), so the class
    runs where its old door (f2ed0dbf1e) ran on the x_prep image alone. Its state lives in the family's one store per
    process (`MojolearnPrepMemberStoreV5` / `MojolearnSelectMemberStoreV2`, named SharedSlots), so either binary's
    entry serves a state the other minted. Every other refusal of the table (an ABI or key mismatch) raises as
    before, and any other family is the table's alone. Once per estimator (the callers keep the plan)."""
    try:
        return member_resolve_family(family, route)
    except error:
        if (family != MEMBER_FAMILY_PREP and family != MEMBER_FAMILY_SELECT) or (
                String(error).find("provider is not published") < 0):
            raise error^
    # The capability probe `member_resolve_family` makes, through this image's entry.
    var probe = MemberCall(route)
    var member = MemberRef(prep_member_local(family, route), 0)
    member.capabilities = member_call(member, MEMBER_OP_CAPABILITIES, probe)
    return member


def prep_member_local(family: Int, route: DeviceRoute) -> EntryRef:
    """The Prep (`MEMBER_FAMILY_PREP`) or else the Select member entry compiled into THIS image, with the layout word
    the member table gives a published entry of `route`'s tier and vendor (`entry_ref_word`, core/member_families.mojo
    `_member_slot`). No table read."""
    var local: NativeDescriptorCall = select_member_v2
    if family == MEMBER_FAMILY_PREP:
        local = prep_member_v2
    return EntryRef(local, entry_ref_word(route.mode, route.vendor, MEMBER_OPERATION_COUNT))


def prep_route_admit(model: PythonObject, entries: PythonObject, context: PythonObject, mut owner: MemberOwner,
    held_caps: XprepCaps, scaler_route: Bool) raises:
    # The x_prep transport entry and its capability bits (the route's held
    # selection, else read by name) and the route's tier and vendor words.
    # Wave 7b PREP-IMG: the words are the transport entry's own (`caps.key`, resolved from the same
    # `x_prep_numeric_mode` / `x_prep_vendor` words the scaler table's key was), not the PREPROCESSING image's scaler
    # table entry: these classes' doors ran on the x_prep image alone, and the table read refused
    # ("this preprocessing image publishes no scaler kernel table entry") where that image is not loaded. Equal
    # words; one table read and one SCALER_OP_DIRECT entry call less per admission. `model`, `context` and
    # `scaler_route` are no longer read (kept: every caller passes them).
    _ = model
    _ = context
    _ = scaler_route
    var caps = held_caps
    if not caps.held:
        caps = xprep_caps(entries)
    var flags = prep_route_flags(entries, caps)
    var vendor = entry_ref_vendor(caps.key)
    var route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    route.mode = entry_ref_mode(caps.key)
    route.vendor = vendor
    route.second = caps.key
    route.has_second = True
    route.flags = flags
    owner.plan.route = route
    owner.pins = entries


def prep_route_flags(entries: PythonObject, caps: XprepCaps) raises -> Int:
    # The route's PREP_ROUTE_* words from the image's capabilities (moved unchanged out of `prep_route_admit`, audit
    # lane A6g, so `prep_function_route` reads the same words).
    var flags = 0
    if caps.has_out:
        flags |= PREP_ROUTE_OUT
    if caps.has_scratch:
        flags |= PREP_ROUTE_SCRATCH
    # TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch
    if caps.has_ranges:
        flags |= PREP_ROUTE_RANGES
    if caps.dev_put:
        flags |= PREP_ROUTE_DEV_PUT
        # The device row gather of a fold (the door's DeviceRows test, read
        # once here; the door per run).
        if py_get(entries, "x_prep_dev_take_rows") is not None:
            flags |= PREP_ROUTE_TAKE_ROWS
    return flags


def prep_function_route(entries: PythonObject, mut owner: MemberOwner, family: Int) raises -> String:
    """The route of a public preprocessing FUNCTION (f_classif, chi2, f_regression, r_regression,
    mutual_info_classif, mutual_info_regression) on the member `family`, decided once per call before any row is read
    (audit lane A6g item 4a; wave 7b PREP-IMG). Those functions' doors needed only the x_prep transport of `entries`
    (`xprep_caps`), so the route is the transport's own: its tier and vendor words, its entry and the PREP_ROUTE_*
    words `prep_route_admit` derives. The member is the one compiled into THIS image (`prep_member_local`): the
    function makes and frees its state inside the call, so nothing is shared with another binary, no member table is
    read and no capability is asked (the doors never read one). Per call: the `xprep_caps` reads the door's run made.
    Returns the empty String when routed; else the text of the transport's refusal (an image that publishes no
    x_prep transport), which the caller raises where its door's run raised it (`EncProg.run`'s `xprep_caps`: after
    X, the targets and their checks), so the refusal, its words and its order are the door's."""
    try:
        var caps = xprep_caps(entries)
        var vendor = entry_ref_vendor(caps.key)
        var route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
        route.mode = entry_ref_mode(caps.key)
        route.vendor = vendor
        route.second = caps.key
        route.has_second = True
        route.flags = prep_route_flags(entries, caps)
        owner.plan.route = route
        owner.pins = entries
    except error:
        return String(error)
    owner.plan.member = MemberRef(prep_member_local(family, owner.plan.route), 0)
    return String()


def prep_stateless_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    mut owner: MemberOwner) raises:
    # The doors' fit runs on the process's default mode and the estimator's
    # stateless route (bindings/prep_stateless_native_door.mojo, prep_normalizer_fit_pack.mojo).
    var mode = context["backend_fields"]["_DEFAULT_MODE"]
    prep_stateless_admit_on(model, fields, kind, stateless_entries(model, mode, context), context, owner)


def prep_stateless_admit_on(model: PythonObject, fields: PythonObject, kind: Int, entries: PythonObject,
    context: PythonObject, mut owner: MemberOwner) raises:
    # The same admission on the image selection `entries` the caller's door already made for this operation (lane
    # pyout-w4e-L6: a transform's miss admits on the fitted mode's image, as the door ran it; no second selection).
    var words = List[Float64](length=PREP_STATELESS_PARAM_COUNT, fill=0.0)
    words[0] = Float64(kind)
    # Binarizer: no threshold here (lane pyout-w4e-L6). The door's fit never read it, so a fit with a threshold
    # float() refuses still fits and a later set_params can fix it; every transform and fit_transform passes the
    # current word in `call.params` [1], read where the door's transform read it
    # (providers/python/prep_binarizer_public_door.mojo `_threshold`). The state's word stays 0.0 (never read by a
    # public call).
    if kind != PREP_KIND_BINARIZER:
        words[1] = Float64(normalizer_norm(fields["norm"]))
    prep_route_admit(model, entries, context, owner, stateless_caps(model, entries), False)
    owner.plan.params = words^


def prep_poly_words(fields: PythonObject, context: PythonObject) raises -> List[Float64]:
    # PolynomialFeatures' parameter words: the door's `_fit` checks, in its order (order, degree), read where the
    # door read them (per fit). Moved from the boundary's `_poly_admit` (lane pyout-w4f-L6).
    var b = builtin_types()
    var order = fields["order"]
    if py_type(order) is not b[].t_str or (String(order) != "C" and String(order) != "F"):
        raise Error("mojolearn: PolynomialFeatures order must be 'C' or 'F'")
    var degrees = poly_degrees(fields, context)
    var words = List[Float64](length=PREP_POLY_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_POLYNOMIAL)
    words[1] = Float64(degrees[0])
    words[2] = Float64(degrees[1])
    words[3] = 1.0 if Bool(py=fields["interaction_only"]) else 0.0
    words[4] = 1.0 if Bool(py=fields["include_bias"]) else 0.0
    return words^


def prep_poly_admit_on(model: PythonObject, fields: PythonObject, entries: PythonObject, context: PythonObject,
    mut owner: MemberOwner) raises:
    # The boundary's `_poly_admit` on the image selection `entries` the caller already made (the selection first,
    # then the door's checks, then the route: the old order).
    var words = prep_poly_words(fields, context)
    prep_route_admit(model, entries, context, owner, stateless_caps(model, entries), False)
    owner.plan.params = words^


def prep_poly_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises:
    # The boundary's `_poly_admit` (moved unchanged): the door's fit selection on the process's default mode.
    var mode = context["backend_fields"]["_DEFAULT_MODE"]
    prep_poly_admit_on(model, fields, stateless_entries(model, mode, context), context, owner)


def prep_sc_rowtotal_state(fields: PythonObject, plan: MemberPlan, d: Int, context: PythonObject) raises -> Int:
    """TotalCountNormalizer's state imported ONCE (lane pyout-w6-L6c, a transform's MISS): `excluded_` as the
    count-data door's `_rowtotal_transform` read it (`prep_fitted_vector`, its size refused in the door's words),
    and the width `d` (X's, which the door checked against n_features_in_). The target travels with each call (the
    door read `target_sum_` per call, after this check). The caller frees the state, or keeps it."""
    var excl = prep_fitted_vector(fields["excluded_"], context)
    if Int(py=excl.size) != d:
        raise Error("RuntimeError: excluded_ does not match n_features_in_")
    var scalars: List[Float64] = [Float64(d), 0.0]  # [1]: unread (each transform passes target_sum_)
    var call = member_new(plan)
    try:
        call.flags = 0
        call.block = PREP_BLOCK_CENTER
        call.x = MemberMatrix(Int(py=classical_address(excl)), 1, d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    _ = excl  # the converted words live past the imports
    return call.state


def prep_sc_scale_state(fields: PythonObject, plan: MemberPlan, d: Int, context: PythonObject,
    mut var_kept: Bool) raises -> Int:
    """ClippedStandardScaler's state imported ONCE (lane pyout-w6-L6c, a transform's MISS): mean_ then scale_ as
    the count-data door's `_scale_transform` read them (`prep_fitted_vector`, in that order; the door's program read
    d words of each: fewer refuse, as they would have been read past; more import the first d), and the width `d`
    (X's, which the door checked against n_features_in_). var_ and n_samples_seen_ are not read by the transform:
    var_ is imported when it holds d words (`var_kept`), else left out, never refused. The caller frees the state,
    or keeps it."""
    var mean = prep_fitted_vector(fields["mean_"], context)
    var std = prep_fitted_vector(fields["scale_"], context)
    if Int(py=mean.size) < d or Int(py=std.size) < d:
        raise Error("RuntimeError: mojolearn: a fitted attribute does not match the fitted sizes")
    var spread = PythonObject(None)
    var_kept = False
    try:
        var given = py_get(fields, "var_")
        if given is not None:
            spread = prep_fitted_vector(given, context)
            var_kept = Int(py=spread.size) >= d
    except:
        var_kept = False
    var scalars: List[Float64] = [Float64(d), 0.0]  # [1] n_samples_seen_: unread by a transform
    var call = member_new(plan)
    try:
        call.flags = 0
        call.block = PREP_BLOCK_CENTER
        call.x = MemberMatrix(Int(py=classical_address(mean)), 1, d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = PREP_BLOCK_SCALE
        call.x = MemberMatrix(Int(py=classical_address(std)), 1, d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = PREP_BLOCK_EXTRA
        call.x = MemberMatrix(Int(py=classical_address(spread)), 1, d) if var_kept else MemberMatrix(0, 1, 0)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    _ = mean  # the converted words live past the imports
    _ = std
    _ = spread
    return call.state


def _hvg_raw(value: PythonObject, words: Int) raises -> Int:
    # The count-data door's `p.own(value, words)` read of a kept-column table (`_hvg_transform`): `words` raw 4-byte
    # words at the object's address, no conversion (none for 0 words: the stage records nothing). Fewer bytes than
    # that refuse (the door's run read past them).
    if words <= 0:
        return 0
    var address = Int(py=classical_address(value))
    if Int(py=value.nbytes) < 4 * words:
        raise Error("RuntimeError: mojolearn: a fitted attribute does not match the fitted sizes")
    return address


def prep_sc_hvg_state(fields: PythonObject, plan: MemberPlan, d: Int, k: Int, csr: Bool,
    context: PythonObject) raises -> Int:
    """HighlyVariableGenes' state imported ONCE (lane pyout-w6-L6d, a transform's MISS): the kept-column table the
    door's `_hvg_transform` read for this X (`_keep_inv`'s d words for a CSR X, else `_keep_idx`'s k words: raw,
    `_hvg_raw`, in the door's read), and the other table when it is usable (read by a later transform of the other
    form; an empty block otherwise, never refused here: the member's transform refuses a table shorter than its
    read). `k` is the n_highly_variable_ the door read first, `d` X's width (checked by the door). The caller keeps
    the two field objects pinned by its owner and re-points each table the state took whole at its view (lane
    pyout-w6-L6e), or frees."""
    var idx_obj = PythonObject(None)
    var inv_obj = PythonObject(None)
    var idx_at = 0
    var inv_at = 0
    var idx_words = 0
    var inv_words = 0
    if csr:
        inv_obj = fields["_keep_inv"]
        inv_at = _hvg_raw(inv_obj, d)
        inv_words = d
        try:
            idx_obj = py_get(fields, "_keep_idx")
            idx_at = _hvg_raw(idx_obj, k)
            idx_words = k
        except:
            idx_at = 0
            idx_words = 0
    else:
        idx_obj = fields["_keep_idx"]
        idx_at = _hvg_raw(idx_obj, k)
        idx_words = k
        try:
            inv_obj = py_get(fields, "_keep_inv")
            inv_at = _hvg_raw(inv_obj, d)
            inv_words = d
        except:
            inv_at = 0
            inv_words = 0
    var scalars: List[Float64] = [Float64(d), Float64(k)]
    var call = member_new(plan)
    try:
        call.flags = 0
        call.block = PREP_BLOCK_INFREQUENT
        call.x = MemberMatrix(idx_at, 1, idx_words)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = PREP_BLOCK_DROP_IDX
        call.x = MemberMatrix(inv_at, 1, inv_words)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    _ = idx_obj  # the tables' words live past the imports
    _ = inv_obj
    return call.state


def prep_sc_regress_state(fields: PythonObject, plan: MemberPlan, d: Int, k: Int, context: PythonObject) raises -> Int:
    """RegressOut's state imported ONCE (lane pyout-w6-L6d, a transform's MISS): covariate_mean_,
    covariate_scale_, mean_ and `_coef` as the count-data door's `_regress_transform` read them
    (`prep_fitted_vector`, in that order), their sizes refused in the door's words (k, k, X's width `d`, k x d;
    `k` the n_covariates_ the door read and matched against the covariates). coef_ is not read by a transform. The
    caller frees the state, or keeps it."""
    var cm = prep_fitted_vector(fields["covariate_mean_"], context)
    var cs = prep_fitted_vector(fields["covariate_scale_"], context)
    var xm = prep_fitted_vector(fields["mean_"], context)
    var coef = prep_fitted_vector(fields["_coef"], context)
    if Int(py=cm.size) != k or Int(py=cs.size) != k or Int(py=xm.size) != d or Int(py=coef.size) != k * d:
        raise Error("RuntimeError: RegressOut's fitted arrays do not match n_covariates_ and n_features_in_")
    var scalars: List[Float64] = [Float64(d), Float64(k)]
    var call = member_new(plan)
    try:
        call.flags = 0
        call.block = PREP_BLOCK_CENTER
        call.x = MemberMatrix(Int(py=classical_address(cm)), 1, k)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = PREP_BLOCK_SCALE
        call.x = MemberMatrix(Int(py=classical_address(cs)), 1, k)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = PREP_BLOCK_EXTRA
        call.x = MemberMatrix(Int(py=classical_address(xm)), 1, d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = PREP_BLOCK_ANCHOR
        call.x = MemberMatrix(Int(py=classical_address(coef)), 1, k * d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    _ = cm  # the converted words live past the imports
    _ = cs
    _ = xm
    _ = coef
    return call.state


def prep_stateless_state(fields: PythonObject, plan: MemberPlan) raises -> Int:
    # A fitted Binarizer / Normalizer is its width.
    if not py_contains(fields, "n_features_in_"):
        raise Error("NotFittedError: this member is not fitted yet")
    if py_type(fields["n_features_in_"]) is not builtin_types()[].t_int:
        raise Error("TypeError: n_features_in_ must be a native integer")
    var scalars: List[Float64] = [Float64(Int(py=fields["n_features_in_"]))]
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 1, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


def _poly_int(fields: PythonObject, name: String) raises -> Int:
    # The boundary's `_int_field` (its words).
    if not py_contains(fields, name):
        raise Error("NotFittedError: this member is not fitted yet")
    if py_type(fields[name]) is not builtin_types()[].t_int:
        raise Error("TypeError: " + name + " must be a native integer")
    return Int(py=fields[name])


def _poly_vector(plan: MemberPlan, mut call: MemberCall, source: PythonObject, block: Int, count: Int,
    context: PythonObject) raises:
    # The boundary's `_import_vector` for a term table vector (never None), its size checked (count < 0: any).
    call.block = block
    call.flags = 0
    var vector = prep_fitted_vector(source, context)
    var size = Int(py=vector.size)
    if count >= 0 and size != count:
        raise Error("RuntimeError: mojolearn: a fitted attribute does not match the fitted sizes")
    call.x = MemberMatrix(Int(py=classical_address(vector)), 1, size)
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    _ = vector


def prep_poly_state(fields: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    """A fitted PolynomialFeatures imported ONCE from the attributes the door's transform read (`n_features_in_`,
    `n_output_features_`, `_poly_index`, `_poly_start`): the boundary's `_fitted_state` polynomial branch, moved here
    unchanged (lane pyout-w4f-L6) so the public adapter imports it without a module cycle."""
    var d = _poly_int(fields, "n_features_in_")
    var scalars: List[Float64] = [Float64(d), Float64(_poly_int(fields, "n_output_features_"))]
    var call = member_new(plan)
    try:
        _poly_vector(plan, call, fields["_poly_index"], PREP_BLOCK_POLY_INDEX, -1, context)
        _poly_vector(plan, call, fields["_poly_start"], PREP_BLOCK_POLY_START, Int(scalars[1]) + 1, context)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


# Lane pyout-w4g-L6: the boundary's QuantileTransformer / PowerTransformer admission, its fitted-field readers
# (`_int_field`, `_import_vector`) and its `_fitted_state` quantile / power branches, moved here unchanged so the
# public adapters the stateless door calls import them without a module cycle (the boundary imports them back).
def prep_quantile_words(fields: PythonObject, mode: PythonObject, entries: PythonObject,
    n_all: Int) raises -> List[Float64]:
    # QuantileTransformer's parameter words, read with the door's `_quantile_fit` checks in its order (after X's
    # admission and the selection on `mode`): output_distribution, subsample, random_state ONLY when the fit's
    # `n_all` rows are subsampled (the door read it only then; `n_all` < 0, the boundary's admission without X: always),
    # n_quantiles (lane pyout-w4g-L6, from the boundary's `_quantile_admit`).
    var b = builtin_types()
    var distribution = fields["output_distribution"]
    if py_type(distribution) is not b[].t_str or (String(distribution) != "uniform" and String(distribution) != "normal"):
        raise Error("mojolearn: invalid output_distribution " + stateless_repr(distribution))
    var words = List[Float64](length=PREP_QUANTILE_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_QUANTILE)
    words[1] = 1.0 if String(distribution) == "normal" else 0.0
    # The door's own subsample read (scikit-learn's refusal below 1).
    var subsample = quantile_subsample_rows(fields["subsample"])
    words[3] = Float64(subsample)
    if n_all < 0 or (subsample >= 0 and n_all > subsample):
        var state = fields["random_state"]
        var seed = PythonObject(0) if state is None else py_call(b[].t_int, state)
        var mask = PythonObject(0xFFFFFFFF)
        words[4] = Float64(Int(py=py_call(b[].t_int.__dict__["__and__"], seed, mask)))
        words[5] = Float64(Int(py=py_call(b[].t_int.__dict__["__and__"], py_call(b[].t_int.__dict__["__rshift__"],
            seed, PythonObject(32)), mask)))
    # max(1, n_quantiles): the door's max(1, min(n_quantiles, n)) is unchanged by it.
    words[2] = Float64(max(1, Int(py=py_call(b[].t_int, fields["n_quantiles"]))))
    words[6] = Float64(stateless_fam(mode, entries))
    words[7] = 1.0 if xprep_r3("work") else 0.0
    return words^


def prep_quantile_admit(model: PythonObject, fields: PythonObject, context: PythonObject,
    mut owner: MemberOwner) raises -> Bool:
    # The door's `_quantile_fit` reads, once here (the door per fit): the selection on the default mode, the words.
    var mode = context["backend_fields"]["_DEFAULT_MODE"]
    var entries = stateless_entries(model, mode, context)
    var words = prep_quantile_words(fields, mode, entries, -1)
    prep_route_admit(model, entries, context, owner, stateless_caps(model, entries), False)
    owner.plan.params = words^
    return True


def prep_power_words(fields: PythonObject, mode: PythonObject, entries: PythonObject) raises -> List[Float64]:
    # PowerTransformer's parameter words, read with the door's `_power_fit` checks in its order (method, standardize)
    # and the binding words of the selection on `mode` (lane pyout-w4g-L6, from the boundary's `_power_admit`).
    var b = builtin_types()
    var method_name = fields["method"]
    if py_type(method_name) is not b[].t_str or (String(method_name) != "yeo-johnson" and String(method_name) != "box-cox"):
        raise Error("mojolearn: invalid method " + stateless_repr(method_name))
    var words = List[Float64](length=PREP_POWER_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_POWER)
    words[1] = 1.0 if String(method_name) == "box-cox" else 0.0
    words[2] = 1.0 if Bool(py=fields["standardize"]) else 0.0
    words[3] = Float64(stateless_fam(mode, entries))
    words[4] = Float64(stateless_pt_flags(mode, entries))
    words[5] = 1.0 if py_get(entries, "x_prep_host_column") is not None else 0.0
    words[6] = 1.0 if String(mode) == "identical" else 0.0
    words[7] = 1.0 if xprep_r3("work") else 0.0
    return words^


def prep_power_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises:
    # The door's `_power_fit` reads, once here (the door per fit): the selection on the default mode, the words.
    var mode = context["backend_fields"]["_DEFAULT_MODE"]
    var entries = stateless_entries(model, mode, context)
    var words = prep_power_words(fields, mode, entries)
    prep_route_admit(model, entries, context, owner, stateless_caps(model, entries), False)
    owner.plan.params = words^


def prep_int_field(fields: PythonObject, name: String) raises -> Int:
    if not py_contains(fields, name):
        raise Error("NotFittedError: this member is not fitted yet")
    if py_type(fields[name]) is not builtin_types()[].t_int:
        raise Error("TypeError: " + name + " must be a native integer")
    return Int(py=fields[name])


# How a fitted vector is imported (lane pyout-w4h-L6). EXACT: the boundary's import, its size must be `count`. The
# public adapters' serving miss (a transform whose hold missed) imports what the old door's transform accepted:
# READ, a vector the door's transform read `count` words of: fewer refuse (the door's kernel read past the vector),
# more import the first `count` (the words the door read); UNREAD, a vector the door's transform never read: None, an
# unconvertible value or fewer than `count` words import an empty block (never a refusal), else the first `count`.
comptime PREP_IMPORT_EXACT = 0
comptime PREP_IMPORT_READ = 1
comptime PREP_IMPORT_UNREAD = 2


def prep_import_vector(plan: MemberPlan, mut call: MemberCall, source: PythonObject, block: Int, count: Int,
    context: PythonObject, how: Int = PREP_IMPORT_EXACT) raises:
    # One fitted vector (None: an empty block), its size checked as `how` says.
    call.block = block
    call.flags = 0
    if source is None:
        call.x = MemberMatrix(0, 1, 0)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        return
    var vector = PythonObject(None)
    if how == PREP_IMPORT_UNREAD:
        var usable = True
        try:
            vector = prep_fitted_vector(source, context)
            usable = Int(py=vector.size) >= count
        except:
            usable = False
        if not usable:
            call.x = MemberMatrix(0, 1, 0)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
            return
    else:
        vector = prep_fitted_vector(source, context)
    var size = Int(py=vector.size)
    if (how == PREP_IMPORT_EXACT and size != count) or size < count:
        raise Error("RuntimeError: mojolearn: a fitted attribute does not match the fitted sizes")
    call.x = MemberMatrix(Int(py=classical_address(vector)), 1, count)
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    _ = vector


def prep_quantile_power_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, serving: Bool = False,
    standardize: Bool = True) raises -> Int:
    # QuantileTransformer / PowerTransformer: the attributes the stateless door's transform reads (the boundary's
    # `_fitted_state` branches for these two kinds). `serving` (the public adapter's transform miss; lane pyout-w4h-L6;
    # QuantileTransformer's quantiles_ not imported, lane pyout-w4i-L6):
    # PowerTransformer's vectors are imported as the door's `_power_apply` read them: lambdas_ always, _mean / _scale
    # when `standardize` (the caller's current word), _pt_anchor / _pt_anchor_kind when _pt_anchor is set (READ);
    # the others UNREAD (an empty block where unusable, the member refuses standardize on a state without them).
    var d = prep_int_field(fields, "n_features_in_")
    var scalars: List[Float64] = [Float64(d)]
    if plan.kind == PREP_KIND_QUANTILE:
        scalars.append(Float64(prep_int_field(fields, "n_quantiles_")))
    var call = member_new(plan)
    try:
        if plan.kind == PREP_KIND_QUANTILE:
            var nq = Int(scalars[1])
            prep_import_vector(plan, call, fields["_q"], PREP_BLOCK_CENTER, nq * d, context)
            prep_import_vector(plan, call, fields["references_"], PREP_BLOCK_SCALE, nq, context)
            # quantiles_ is (n_quantiles_, features): read as a C-order float32 matrix. A serving import (the public
            # adapter's transform miss; lane pyout-w4i-L6) skips it: the door's transform never read quantiles_, the
            # member's transforms never read the block, and the adapter's miss PACK leaves the field as it was (the
            # state's EXTRA block stays empty).
            if not serving:
                var quantiles = scaler_input(fields["quantiles_"], 2, True, context)
                if Int(py=quantiles.size) != nq * d:
                    raise Error("RuntimeError: QuantileTransformer fitted quantiles do not match n_quantiles_")
                call.block = PREP_BLOCK_EXTRA
                call.flags = 0
                call.x = MemberMatrix(Int(py=classical_address(quantiles)), 1, nq * d)
                _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
                _ = quantiles
        else:
            if not serving:
                prep_import_vector(plan, call, fields["lambdas_"], PREP_BLOCK_EXTRA, d, context)
                prep_import_vector(plan, call, fields["_mean"], PREP_BLOCK_CENTER, d, context)
                prep_import_vector(plan, call, fields["_scale"], PREP_BLOCK_SCALE, d, context)
                prep_import_vector(plan, call, py_get(fields, "_pt_anchor"), PREP_BLOCK_ANCHOR, d, context)
                prep_import_vector(plan, call, py_get(fields, "_pt_anchor_kind"), PREP_BLOCK_ANCHOR_KIND, d, context)
            else:
                var moments = PREP_IMPORT_READ if standardize else PREP_IMPORT_UNREAD
                var anchor = py_get(fields, "_pt_anchor")
                var anchored = PREP_IMPORT_READ if anchor is not None else PREP_IMPORT_UNREAD
                prep_import_vector(plan, call, fields["lambdas_"], PREP_BLOCK_EXTRA, d, context, PREP_IMPORT_READ)
                prep_import_vector(plan, call, py_get(fields, "_mean"), PREP_BLOCK_CENTER, d, context, moments)
                prep_import_vector(plan, call, py_get(fields, "_scale"), PREP_BLOCK_SCALE, d, context, moments)
                prep_import_vector(plan, call, anchor, PREP_BLOCK_ANCHOR, d, context, anchored)
                prep_import_vector(plan, call, py_get(fields, "_pt_anchor_kind"), PREP_BLOCK_ANCHOR_KIND, d, context,
                                   anchored)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


# Lane pyout-w4g-L6: the boundary's SimpleImputer admission (`_imputer_admit`), its fitted index import
# (`_import_indices`) and its fitted-state import (`_imputer_state`), moved here unchanged so the public adapter the
# encode door calls imports them without a module cycle (the boundary imports them back).
def prep_imputer_words(fields: PythonObject, mode: PythonObject, entries: PythonObject,
    context: PythonObject) raises -> List[Float64]:
    # SimpleImputer's parameter words with the encode door's `_imputer_fit` checks and reads in its order (strategy,
    # fill_value's type, missing_values, keep_empty_features, add_indicator, fill_value's value), then the binding
    # words of the selection on `mode` (lane pyout-w4g-L6, from the boundary's `_imputer_admit`).
    var strategy_field = fields["strategy"]
    # A callable strategy would be user Python code run per column in fit; it
    # is refused with every other value that is not one of the four names.
    var name = String(strategy_field) if enc_is_str(strategy_field) else String("")
    var strategy = IMP_MEAN
    if name == "median":
        strategy = IMP_MEDIAN
    elif name == "most_frequent":
        strategy = IMP_MOST_FREQUENT
    elif name == "constant":
        strategy = IMP_CONSTANT
    elif name != "mean":
        raise Error("mojolearn: SimpleImputer strategy " + stateless_repr(strategy_field) + " is not valid")
    var konst = strategy == IMP_CONSTANT
    var fill_value = fields["fill_value"]
    if konst and fill_value is not None and not enc_real_like(fill_value, context):
        raise Error("TypeError: mojolearn: SimpleImputer fill_value must be numeric")
    var mark = enc_missing_mark(fields["missing_values"])
    var words = List[Float64](length=PREP_IMPUTER_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_IMPUTER)
    words[1] = Float64(strategy)
    words[2] = 1.0 if mark[0] else 0.0
    words[3] = mark[1]
    words[7] = 1.0 if enc_truth(fields["keep_empty_features"]) else 0.0
    words[8] = 1.0 if enc_truth(fields["add_indicator"]) else 0.0
    words[6] = enc_float(fill_value) if konst and fill_value is not None else 0.0
    words[4] = 1.0 if strategy == IMP_MEDIAN and enc_qselect(mode, entries, context) else 0.0
    words[5] = 1.0 if (stateless_fam(mode, entries) & IDN_STATS_BLOCKED) != 0 else 0.0
    words[9] = 1.0 if xprep_r3("work") else 0.0
    return words^


def prep_imputer_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises:
    # The encode door's `_imputer_fit` UNPACK, read once here: the selection on the default mode, the words.
    var mode = context["backend_fields"]["_DEFAULT_MODE"]
    var entries = scaler_entries(model, mode, context)
    var words = prep_imputer_words(fields, mode, entries, context)
    prep_route_admit(model, entries, context, owner, enc_caps(model, entries), False)
    owner.plan.params = words^


def prep_import_indices(plan: MemberPlan, mut call: MemberCall, value: PythonObject, block: Int, d: Int) raises:
    # A fitted list of column indices (`_keep`, `_indicator`) as float32 words.
    var b = builtin_types()
    var items = py_call(b[].t_list, value)
    var words = List[Float32](capacity=len(items))
    for i in range(len(items)):  # driver-loop: over fitted column indices (feature metadata)
        var j = Int(py=py_call(b[].t_int, items[i]))
        if j < 0 or j >= d:
            raise Error("RuntimeError: mojolearn: a SimpleImputer fitted column index is out of range")
        words.append(Float32(j))
    call.block = block
    call.flags = 0
    call.x = MemberMatrix(Int(words.unsafe_ptr()), 1, len(words))
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    _ = len(words)


def prep_imputer_state(fields: PythonObject, context: PythonObject, plan: MemberPlan,
    serving: Bool = False) raises -> Int:
    # The attributes the encode door's `_imputer_transform` reads. `serving` (the public adapter's transform miss;
    # lane pyout-w4h-L6): `_fill` READ (the door's kernel read d words of it), `statistics_` UNREAD (the door's
    # transform never read it: an empty block where unusable, and the adapter's PACK leaves the field as it was).
    var d = prep_int_field(fields, "n_features_in_")
    var statistics = py_get(fields, "statistics_") if serving else fields["statistics_"]
    var shared = statistics is fields["_fill"]
    var scalars: List[Float64] = [Float64(d), 1.0 if shared else 0.0]
    var call = member_new(plan)
    try:
        prep_import_vector(plan, call, statistics, PREP_BLOCK_CENTER, d, context,
                           PREP_IMPORT_UNREAD if serving else PREP_IMPORT_EXACT)
        prep_import_vector(plan, call, fields["_fill"], PREP_BLOCK_SCALE, d, context,
                           PREP_IMPORT_READ if serving else PREP_IMPORT_EXACT)
        prep_import_indices(plan, call, fields["_keep"], PREP_BLOCK_EXTRA, d)
        prep_import_indices(plan, call, fields["_indicator"], PREP_BLOCK_ANCHOR, d)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


# Lane pyout-w4h-L6: the boundary's KBinsDiscretizer admission (`_kbins_admit`) and fitted-state import
# (`_kbins_state`), moved unchanged so the public adapter imports them without a module cycle (the boundary imports
# them back).
def prep_kbins_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises -> Bool:
    # The encode door's `_kbins_fit` UNPACK, in its order, read once here
    # (the door per fit). subsample and random_state through the door's own
    # `kbins_sample_words` (scikit-learn's refusals; a RandomState is
    # refused at the draw, which depends on the rows: word [10]).
    var b = builtin_types()
    var encode = fields["encode"]
    var encode_text = String(encode) if enc_is_str(encode) else String("")
    if encode_text != "onehot" and encode_text != "onehot-dense" and encode_text != "ordinal":
        raise Error("mojolearn: invalid encode " + stateless_repr(encode))
    var strategy = enc_kbins_strategy(fields)
    var mode = context["backend_fields"]["_DEFAULT_MODE"]
    var entries = scaler_entries(model, mode, context)
    var words = List[Float64](length=PREP_KBINS_HEADER, fill=0.0)
    words[0] = Float64(PREP_KIND_KBINS)
    words[1] = Float64(PREP_KBINS_ORDINAL if encode_text == "ordinal" else (
        PREP_KBINS_ONEHOT_DENSE if encode_text == "onehot-dense" else PREP_KBINS_ONEHOT))
    words[2] = Float64(strategy)
    var sample = enc_kbins_sample(fields, context)
    words[3] = Float64(sample.rows)
    words[4] = Float64(sample.lo)
    words[5] = Float64(sample.hi)
    words[10] = 1.0 if sample.rng else 0.0
    words[6] = 1.0 if (stateless_fam(mode, entries) & IDN_STATS_BLOCKED) != 0 else 0.0
    words[7] = 1.0 if xprep_r3("work") else 0.0
    var n_bins = fields["n_bins"]
    if stateless_int_like(n_bins, context):
        words[9] = Float64(Int(py=py_call_typed(b[].t_int, n_bins)))
    else:
        var items = py_call_typed(b[].t_list, n_bins)
        words[8] = Float64(len(items))
        for i in range(len(items)):  # driver-loop: over the per-column n_bins argument
            words.append(Float64(Int(py=py_call_typed(b[].t_int, items[i]))))
    prep_route_admit(model, entries, context, owner, enc_caps(model, entries), False)
    owner.plan.params = words^
    return True


def prep_kbins_state(fields: PythonObject, context: PythonObject, plan: MemberPlan,
    serving: Bool = False) raises -> Int:
    # The attributes the encode door's `_kbins_transform` reads. `serving` (the public adapter's transform miss; lane
    # pyout-w4h-L6): `_edges` and `_ne` READ (the door's kernel read d x _stride and d words of them).
    var d = prep_int_field(fields, "n_features_in_")
    var stride = prep_int_field(fields, "_stride")
    var scalars: List[Float64] = [Float64(d), Float64(stride)]
    var call = member_new(plan)
    try:
        var how = PREP_IMPORT_READ if serving else PREP_IMPORT_EXACT
        prep_import_vector(plan, call, fields["_edges"], PREP_BLOCK_CENTER, d * stride, context, how)
        prep_import_vector(plan, call, fields["_ne"], PREP_BLOCK_SCALE, d, context, how)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


# Lane pyout-w4i-L6: the boundary's `_spline_admit` / `_spline_state`, moved unchanged.
def prep_spline_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises:
    # The boundary's admission: the selection on the process's default mode, then `prep_spline_admit_on`.
    var mode = context["backend_fields"]["_DEFAULT_MODE"]
    prep_spline_admit_on(model, fields, context, owner, mode, scaler_entries(model, mode, context))


def prep_spline_admit_on(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner,
    mode: PythonObject, entries: PythonObject) raises:
    # Lane pyout-w4i-L6: the moved `_spline_admit` body on the caller's selection (`mode`, `entries`: the public
    # adapter resolves them once per fit, as the door's `_spline_fit` did).
    # The encode door's `_spline_fit` UNPACK, in its order, read once here
    # (the door per fit): `_spline_checks`, the extrapolation, the degree,
    # the knots argument (the user's rows as float32 words; their shape and
    # order are checked at the fit, where the feature count is known).
    var b = builtin_types()
    enc_spline_checks(fields)
    var extrap_field = fields["extrapolation"]
    var extrap = enc_extrapolation(extrap_field)
    var words = List[Float64](length=PREP_SPLINE_HEADER, fill=0.0)
    words[0] = Float64(PREP_KIND_SPLINE)
    words[1] = Float64(Int(py=py_call_typed(b[].t_int, fields["degree"])))
    words[4] = Float64(extrap)
    words[5] = 1.0 if String(extrap_field) == "error" else 0.0
    words[6] = 1.0 if String(fields["handle_missing"]) == "error" else 0.0
    words[7] = 1.0 if enc_truth(fields["include_bias"]) else 0.0
    words[11] = 1.0 if String(fields["order"]) == "F" else 0.0
    var knots_arg = fields["knots"]
    if enc_is_str(knots_arg):
        var knot_kind = String(knots_arg)
        if knot_kind != "uniform" and knot_kind != "quantile":
            raise Error("mojolearn: invalid knots " + stateless_repr(knots_arg))
        words[2] = 1.0 if knot_kind == "quantile" else 2.0
        words[3] = Float64(Int(py=py_call_typed(b[].t_int, fields["n_knots"])))
    else:
        var rows = enc_knot_rows(knots_arg, context)
        var r = len(rows)
        var c = len(rows[0]) if r > 0 else 0
        for i in range(r):  # driver-loop: over the user knots rows
            if len(rows[i]) != c:
                c = -1
        words[2] = 0.0
        words[12] = Float64(r)
        words[13] = Float64(c)
        if c > 0:
            for i in range(r):  # driver-loop: over the user knots rows
                for j in range(c):  # driver-loop: over one user knots row
                    words.append(Float64(enc_f32(rows[i][j])))
    words[8] = 1.0 if enc_spline_fused(mode, entries) else 0.0
    words[9] = 1.0 if (stateless_fam(mode, entries) & IDN_STATS_BLOCKED) != 0 else 0.0
    words[10] = 1.0 if xprep_r3("work") else 0.0
    prep_route_admit(model, entries, context, owner, enc_caps(model, entries), False)
    owner.plan.params = words^


def prep_spline_state(fields: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    # The attributes the encode door's `_spline_transform` reads.
    var d = prep_int_field(fields, "n_features_in_")
    var nk = prep_int_field(fields, "_nk")
    var k = prep_int_field(fields, "_k")
    var scalars: List[Float64] = [Float64(d), Float64(nk), Float64(k), Float64(prep_int_field(fields, "n_features_out_"))]
    var call = member_new(plan)
    try:
        prep_import_vector(plan, call, fields["_knots"], PREP_BLOCK_CENTER, d * (nk + 2 * k), context)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


# ---------------------------------------------------------------- the category encoders
# Lane pyout-w5-L6: OrdinalEncoder's and OneHotEncoder's admission and import moved unchanged from the boundary
# (providers/python/member_prep_boundary_door.mojo `_encoder_route`, `_encoder_words`, `_ordinal_admit`,
# `_onehot_admit`, `_encoder_state`, which it imports back under those names), over the encoders' UNPACK helpers in
# bindings/prep_encode_cats_unpack.mojo, so a public encoder adapter the encode door calls imports them without a
# module cycle.
def _encoder_route(mode: PythonObject, entries: PythonObject) raises -> Float64:
    # The door's category fit route (`_auto_fit`, `_cat_fit`): the packed
    # route first on the FAST image built with x_prep_cls2_cat (the member
    # falls back to the scan as the door), the scan with unique scans, else
    # the sort with unique_cols.
    var fast = enc_fast_unique(mode, entries)
    var cls2 = enc_cls2_cat(mode, entries)
    var route = Int(CAT_FIT_UNIQUE)
    if (cls2 & 1) != 0 and fast:
        route = Int(CAT_FIT_PACK_PRESENT) if (cls2 & 2) != 0 else Int(CAT_FIT_PACK_SORT)
    elif fast:
        route = Int(CAT_FIT_SCAN)
    return Float64(route)


def _encoder_words(mut words: List[Float64], tail: Int, grouping: Bool, fields: PythonObject,
    context: PythonObject) raises:
    """The encoders' shared words (core/prep_member.mojo): the grouping
    parameters as `_fit_infrequent` reads them, and the given category
    lists (DATA: each value as the door's `encode_given_words` reads it, once
    here; the checks run at FIT in the door's order)."""
    words[tail] = 1.0 if grouping else 0.0
    var max_categories = fields["max_categories"]
    words[tail + 1] = -1.0 if max_categories is None else Float64(
        Int(py=py_call(builtin_types()[].t_int, max_categories)))
    var mf = enc_min_frequency(fields["min_frequency"], context)
    words[tail + 2] = Float64(mf[0])
    words[tail + 3] = mf[1]
    _category_list_words(words, tail, fields["categories"], context)


def _category_list_words(mut words: List[Float64], tail: Int, categories: PythonObject, context: PythonObject) raises:
    # The given category lists' words of `_encoder_words` (lane pyout-w5-L6: split unchanged; TargetEncoder's
    # admission reads its lists the same way): [tail + 4] -1 for 'auto', else c and the c lists.
    if enc_is_str(categories) and String(categories) == "auto":
        words[tail + 4] = -1.0
        return
    var lists = py_call(builtin_types()[].t_list, categories)
    words[tail + 4] = Float64(len(lists))
    for j in range(len(lists)):  # driver-loop: over the given category lists (user category lists)
        var column = enc_given_words(lists[j], context)
        words.append(Float64(len(column)))
        for i in range(len(column)):  # driver-loop: over one user category list
            words.append(Float64(column[i]))


def prep_ordinal_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises -> Bool:
    # The encode door's `_precheck` and `_ordinal_fit` UNPACK, in its order
    # and words, read once here (the door per fit): every form (categories
    # 'auto' or given, the infrequent grouping, the FAST image's packed
    # category route) is a member route (lane mf-enc6).
    return prep_ordinal_admit_on(model, fields, PythonObject(None), context, owner)


def prep_ordinal_admit_on(model: PythonObject, fields: PythonObject, given_entries: PythonObject,
    context: PythonObject, mut owner: MemberOwner) raises -> Bool:
    # Lane pyout-w5-L6: `prep_ordinal_admit`'s body (unchanged) on an image selection the caller already made for this
    # fit (`given_entries`, on the process's default mode: the public adapter's, as the door's `_ordinal_fit` read
    # it), else the selection made here at the same point, after the checks.
    var grouping = enc_check_infrequent(fields, context)
    var handle = fields["handle_unknown"]
    var handle_text = String(handle) if enc_is_str(handle) else String("")
    if handle_text != "error" and handle_text != "use_encoded_value":
        raise Error("mojolearn: invalid handle_unknown " + stateless_repr(handle))
    var use = handle_text == "use_encoded_value"
    var unknown_value = fields["unknown_value"]
    if use and not enc_real_like(unknown_value, context):
        raise Error("TypeError: mojolearn: unknown_value must be a number when handle_unknown='use_encoded_value'")
    var emv = fields["encoded_missing_value"]
    if not enc_real_like(emv, context):
        raise Error("TypeError: mojolearn: encoded_missing_value must be a number (or NaN)")
    var mode = context["backend_fields"]["_DEFAULT_MODE"]
    var entries = given_entries
    if entries is None:
        entries = scaler_entries(model, mode, context)
    var words = List[Float64](length=PREP_ORDINAL_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_ORDINAL)
    words[1] = _encoder_route(mode, entries)
    words[2] = 1.0 if enc_c08_route(mode, entries, 4) else 0.0
    words[3] = 1.0 if xprep_r3("work") else 0.0
    words[4] = 1.0 if use else 0.0
    if use:
        words[5] = enc_float(unknown_value)
        words[6] = 1.0 if stateless_int_like(unknown_value, context) else 0.0
    words[7] = enc_float(emv)
    words[8] = 1.0 if stateless_int_like(emv, context) else 0.0
    _encoder_words(words, PREP_ENC_TAIL_ORDINAL, grouping, fields, context)
    prep_route_admit(model, entries, context, owner, enc_caps(model, entries), False)
    owner.plan.params = words^
    return True


def prep_onehot_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises -> Bool:
    # The encode door's `_precheck` and `_onehot_fit` UNPACK, in its order
    # and words, read once here: the ordinal admit's forms, a drop given per
    # column (DATA: each value's NaN flag, float32 word and str() text, as
    # `encode_drop_given` reads them) and every handle_unknown (the
    # transform's warnings are the state's notice words) are member routes
    # (lane mf-enc6).
    return prep_onehot_admit_on(model, fields, PythonObject(None), context, owner)


def prep_onehot_admit_on(model: PythonObject, fields: PythonObject, given_entries: PythonObject,
    context: PythonObject, mut owner: MemberOwner) raises -> Bool:
    # Lane pyout-w5-L6: `prep_onehot_admit`'s body (unchanged) on an image selection the caller already made for this
    # fit (`given_entries`, as `prep_ordinal_admit_on`), else the selection made here at the same point.
    var grouping = enc_check_infrequent(fields, context)
    var handle = fields["handle_unknown"]
    var text = String(handle) if enc_is_str(handle) else String("")
    if text != "error" and text != "ignore" and text != "infrequent_if_exist" and text != "warn":
        raise Error("mojolearn: OneHotEncoder handle_unknown=" + stateless_repr(handle) + " is not valid")
    var drop = fields["drop"]
    if enc_is_str(drop) and String(drop) != "first" and String(drop) != "if_binary":
        raise Error("mojolearn: OneHotEncoder drop must be None, 'first', 'if_binary' or one category "
                    + "per feature")
    var word = encode_drop_word(drop)
    var mode = context["backend_fields"]["_DEFAULT_MODE"]
    var entries = given_entries
    if entries is None:
        entries = scaler_entries(model, mode, context)
    var words = List[Float64](length=PREP_ONEHOT_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_ONEHOT)
    words[1] = _encoder_route(mode, entries)
    words[2] = 1.0 if enc_c08_route(mode, entries, 2) else 0.0
    words[3] = 1.0 if xprep_r3("work") else 0.0
    var handle_code = Int(PREP_ONEHOT_WARN)
    if text == "error":
        handle_code = Int(PREP_ONEHOT_ERROR)
    elif text == "ignore":
        handle_code = Int(PREP_ONEHOT_IGNORE)
    elif text == "infrequent_if_exist":
        handle_code = Int(PREP_ONEHOT_INFREQUENT)
    words[4] = Float64(handle_code)
    words[5] = Float64(Int(OH_DROP_GIVEN) if word < 0 else word)
    _encoder_words(words, PREP_ENC_TAIL_ONEHOT, grouping, fields, context)
    if word < 0:
        var given = encode_drop_given(drop, context)
        words[PREP_ENC_TAIL_ONEHOT + 5] = Float64(len(given.values))
        for j in range(len(given.values)):  # driver-loop: over the per-column drop arguments
            words.append(1.0 if given.nan[j] else 0.0)
            words.append(Float64(given.values[j]))
            var points = List[Float64]()
            for cp in given.texts[j].codepoints():  # driver-loop: over one drop value's str() text
                points.append(Float64(Int(cp)))
            words.append(Float64(len(points)))
            for c in range(len(points)):  # driver-loop: over one drop value's str() text
                words.append(points[c])
    prep_route_admit(model, entries, context, owner, enc_caps(model, entries), False)
    owner.plan.params = words^
    return True


def prep_encoder_state(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    """The attributes the encode door's transform reads: the category record
    of `categories_` (`_category_record`: kept in the prepared-owner registry,
    never in the instance dictionary), `_missing`, and the infrequent
    grouping `_grouping` / `_infrequent` (lane mf-enc6) as the state's
    export words."""
    var d = prep_int_field(fields, "n_features_in_")
    if not py_contains(fields, "categories_") or not py_contains(fields, "_missing"):
        raise Error("NotFittedError: this member is not fitted yet")
    if not py_contains(fields, "_grouping") or not py_contains(fields, "_infrequent"):
        raise Error("NotFittedError: this member is not fitted yet")
    var grouping = fields["_grouping"]
    var group_words = List[Float32]()
    var inf_words = List[Float32]()
    if grouping is not None:
        var infrequent = fields["_infrequent"]
        if len(grouping) != d or infrequent is None or len(infrequent) != d:
            raise Error("RuntimeError: mojolearn: a fitted attribute does not match the fitted sizes")
        for j in range(d):  # driver-loop: over the per-column groupings (feature metadata)
            var g = List[Int]() if grouping[j] is None else enc_index_list(grouping[j])
            var f = List[Int]() if infrequent[j] is None else enc_index_list(infrequent[j])
            group_words.append(Float32(len(g)))
            for i in range(len(g)):  # driver-loop: over one column grouping
                group_words.append(Float32(g[i]))
            inf_words.append(Float32(len(f)))
            for i in range(len(f)):  # driver-loop: over one column's infrequent categories
                inf_words.append(Float32(f[i]))
    var record = enc_category_record(model, fields["categories_"], context)
    if len(record[4]) != d:
        raise Error("RuntimeError: mojolearn: a fitted attribute does not match the fitted sizes")
    var kmax = Int(py=record[3])
    var missing_list = enc_index_list(fields["_missing"])
    if len(missing_list) != d:
        raise Error("RuntimeError: mojolearn: a fitted attribute does not match the fitted sizes")
    var missing = List[Float32](capacity=d)
    for j in range(d):  # driver-loop: over the per-column NaN slots (feature metadata)
        missing.append(Float32(missing_list[j]))
    # OneHotEncoder: `_drop_after` (None: no drop), as the door's `_onehot_drops`.
    var drops = List[Float32](length=d, fill=Float32(-1))
    if plan.kind == PREP_KIND_ONEHOT:
        if not py_contains(fields, "_drop_after"):
            raise Error("NotFittedError: this member is not fitted yet")
        var after = fields["_drop_after"]
        if after is not None:
            if len(after) != d:
                raise Error("RuntimeError: mojolearn: a fitted attribute does not match the fitted sizes")
            for j in range(d):  # driver-loop: over the per-column drop indices (feature metadata)
                if after[j] is not None:
                    drops[j] = Float32(Int(py=after[j]))
    var scalars: List[Float64] = [Float64(d), Float64(kmax)]
    var call = member_new(plan)
    try:
        prep_import_vector(plan, call, record[2], PREP_BLOCK_CENTER, Int(py=record[6]), context)
        prep_import_vector(plan, call, record[5], PREP_BLOCK_SCALE, d, context)
        call.block = PREP_BLOCK_EXTRA
        call.flags = 0
        call.x = MemberMatrix(Int(missing.unsafe_ptr()), 1, d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        if plan.kind == PREP_KIND_ONEHOT:
            call.block = PREP_BLOCK_ANCHOR
            call.x = MemberMatrix(Int(drops.unsafe_ptr()), 1, d)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        if len(group_words) > 0:
            call.block = PREP_BLOCK_GROUPS
            call.x = MemberMatrix(Int(group_words.unsafe_ptr()), 1, len(group_words))
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
            call.block = PREP_BLOCK_INFREQUENT
            call.x = MemberMatrix(Int(inf_words.unsafe_ptr()), 1, len(inf_words))
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    _ = len(missing)
    _ = len(drops)
    _ = len(group_words)
    _ = len(inf_words)
    _ = record
    return call.state


def prep_target_admit_on(model: PythonObject, fields: PythonObject, mode: PythonObject, entries: PythonObject,
    context: PythonObject, mut owner: MemberOwner, staged: Bool, cv: Int, seed_lo: Int, seed_hi: Int,
    shuffle: Bool) raises:
    """TargetEncoder's admission (lane pyout-w5-L6): the encode door's `_target_run` reads, in its order, on the
    door's image selection (`mode`, `entries`): the category route (the encoders' `_encoder_route`), the C08 word
    (`x_prep_c08_routes` bit 1), the work region, the given category lists (DATA, as `_given_categories` read
    them; checked at FIT), the device-codes switch (`_target_scratch`), smooth, the host column word; `staged`
    (fit_transform with an integer cv): the folds' words the door's `_target_fit_transform` read (`cv`, the seed,
    shuffle; 0 for a fit, which reads none of them)."""
    var words = List[Float64](length=PREP_TARGET_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_TARGET)
    words[1] = _encoder_route(mode, entries)
    words[2] = 1.0 if enc_c08_route(mode, entries, 1) else 0.0
    words[3] = 1.0 if xprep_r3("work") else 0.0
    words[PREP_ENC_TAIL_TARGET + 1] = -1.0
    _category_list_words(words, PREP_ENC_TAIL_TARGET, fields["categories"], context)
    words[4] = 1.0 if prep_target_scratch(mode, entries) else 0.0
    var smooth = fields["smooth"]
    words[6] = -1.0 if (enc_is_str(smooth) and String(smooth) == "auto") else enc_float(smooth)
    words[5] = 1.0 if py_get(entries, "x_prep_host_column") is not None else 0.0
    if staged:
        words[7] = Float64(cv)
        words[8] = Float64(seed_lo)
        words[9] = Float64(seed_hi)
        words[10] = 1.0 if shuffle else 0.0
    prep_route_admit(model, entries, context, owner, enc_caps(model, entries), False)
    owner.plan.params = words^


def prep_target_serving_words(mode: PythonObject, entries: PythonObject) raises -> List[Float64]:
    # A transform's TargetEncoder words after a MISS (lane pyout-w5-L6): the kind, the work region word and the
    # device-codes switch of the fitted mode's image (the door's transform read `_target_scratch(numeric_mode_)`).
    var words = List[Float64](length=PREP_TARGET_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_TARGET)
    words[3] = 1.0 if xprep_r3("work") else 0.0
    words[4] = 1.0 if prep_target_scratch(mode, entries) else 0.0
    words[PREP_ENC_TAIL_TARGET + 1] = -1.0
    return words^


def prep_target_serving_state(record: PythonObject, fields: PythonObject, context: PythonObject,
    plan: MemberPlan, columns: Int) raises -> Int:
    """TargetEncoder's state imported once (lane pyout-w5-L6, a transform's MISS): the category record's block and
    sizes, `_T` and `_cmax` as the door's transform read them (`Int(py=...)`), and the `_enc` / `_meta` words its
    program read (`prep_fitted_vector`, as `_fitted_flat` converted them: fewer than r x cmax x T / 2 T words refuse,
    the door's kernel read past them; more import the words it read). `columns`: X's width; te_apply read the
    encodings of r = min(columns, len(categories_)) columns (lane pyout-w6-L6c: a `categories_` wider than X served
    with an `_enc` of X's columns, as the door did). The caller frees the state, or keeps it."""
    var d = len(record[4])
    var kmax = Int(py=record[3])
    var T = Int(py=fields["_T"])
    var cmax = Int(py=fields["_cmax"])
    var read = min(columns, d)
    var scalars: List[Float64] = [Float64(d), Float64(kmax), Float64(T), Float64(cmax)]
    var call = member_new(plan)
    try:
        call.flags = 0
        call.block = PREP_BLOCK_CENTER
        call.x = MemberMatrix(Int(py=classical_address(record[2])), 1, Int(py=record[6]))
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = PREP_BLOCK_SCALE
        call.x = MemberMatrix(Int(py=classical_address(record[5])), 1, d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        prep_import_vector(plan, call, fields["_enc"], PREP_BLOCK_EXTRA, read * cmax * T, context, PREP_IMPORT_READ)
        prep_import_vector(plan, call, fields["_meta"], PREP_BLOCK_ANCHOR, 2 * T, context, PREP_IMPORT_READ)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    _ = record  # the record's block and size words live past the imports
    return call.state


def prep_encoder_serving_state(record: PythonObject, plan: MemberPlan) raises -> Int:
    """Lane pyout-w5-L6: the state a public encoder transform serves (its hold missed), imported once from the
    fitted category record (`_category_record` of the model's current `categories_`: the door's own build, which
    its transform read): the (d, kmax) block, the d sizes, kmax and the width. Every other word the door's transform
    read (the handle words, `_missing`, `_grouping`, `_drop_after`, `_infrequent`) travels with each call
    (core/prep_member.mojo PREP_ENC_WORDS_GIVEN), so the NaN slots and the drops are imported as -1 (never read under
    that flag) and nothing the door's transform accepted is refused here. The caller frees the state, or keeps it."""
    var d = len(record[4])
    var kmax = Int(py=record[3])
    var block_words = Int(py=record[6])
    var scalars: List[Float64] = [Float64(d), Float64(kmax)]
    var unread = List[Float32](length=max(d, 1), fill=Float32(-1))
    var call = member_new(plan)
    try:
        call.flags = 0
        call.block = PREP_BLOCK_CENTER
        call.x = MemberMatrix(Int(py=classical_address(record[2])), 1, block_words)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = PREP_BLOCK_SCALE
        call.x = MemberMatrix(Int(py=classical_address(record[5])), 1, d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = PREP_BLOCK_EXTRA
        call.x = MemberMatrix(Int(unread.unsafe_ptr()), 1, d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        if plan.kind == PREP_KIND_ONEHOT:
            call.block = PREP_BLOCK_ANCHOR
            call.x = MemberMatrix(Int(unread.unsafe_ptr()), 1, d)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    _ = len(unread)
    _ = record  # the record's block and size words live past the imports
    return call.state
