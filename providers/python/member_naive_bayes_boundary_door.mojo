# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the NaiveBayes family: its place in
`bindings/member_boundary_door.mojo` (recipe: MEMBER-ABI-V2.md; worked form
providers/python/member_linear_boundary_door.mojo). Kind 0 is GaussianNB
(`_mojolearn_member = (MEMBER_FAMILY_NAIVE_BAYES, 0)` on the class), kinds
1 to 3 MultinomialNB, BernoulliNB and ComplementNB, kind 4 CategoricalNB
(lane mf-shap2, 2026-11-23); a kind the member entry does not serve
(core/naive_bayes_member.mojo `naive_bayes_kind_published`) is not
published (admit answers False and the caller keeps its door).

  * `naive_bayes_member_admit` (UNPACK, once per member): the estimator's
    own parameter checks (`var_smoothing` and the values of `priors`;
    `alpha` and the values of `class_prior` for the discrete kinds), its
    numeric mode, the x_prep image its own fit selects
    (bindings/prep_classify_prog_door.mojo `cls_selection`: the device
    route's held selection, else resolved and kept), that image's transport
    entry in the route's entry slot, its capabilities and mode bits in
    `route.flags`, and the parameter words of core/naive_bayes_member.mojo.
    The switch the door reads per fit (the R3 `work` choice) is read once
    here.
  * `naive_bayes_member_pack` (PACK): the fitted attributes the estimator's
    own fit writes (bindings/prep_classify_native_door.mojo `_gnb_publish`,
    `_params`),
    from the member state's blocks. The class labels are the caller's
    (`member_pack_labeled` writes `classes_`).
  * `naive_bayes_member_state` (UNPACK): a member state from a fitted
    estimator.

SERIAL BY NATURE: one member's admission or publication (field reads and
one copy per fitted block); a caller runs its members in parallel.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.member_owner_unpack import MemberOwner
from bindings.py_balanced import py_call, py_contains, py_get, py_item, py_setitem, py_type
from bindings.classical_arrays_door import classical_address, classical_typed, classical_dtype_str, classical_c_order
from bindings.native_loaded_module_door import native_loaded_module
from bindings.native_array_storage_door import native_array_empty
from bindings.classical_arrays_door import classical_wrap_array
from bindings.prep_keys_unpack import prep_keys
from bindings.prep_classify_prog_door import cls_selection, cls_image_plan, f32_array, f32_input
from bindings.prep_classify_common_door import (
    cls_requested_mode, cls_mode, cls_entry, cls_float, idn_fam, idn_int, float_list, check_priors, given_priors,
    gnb_refuse, nb_alpha, IDN_CLASS_ONEPASS, IDN_NB_ONEPASS, IDN_NB_CSR, IDN_NB_CSR_DENSE,
)
from bindings.x_prep_native_owner_run import xprep_r3
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.entry_table import entry_ref_mode, entry_ref_vendor
from core.hostptr import f32_ptr
from core.naive_bayes_member import (
    NB_KIND_GAUSSIAN, NB_KIND_MULTINOMIAL, NB_KIND_BERNOULLI, NB_KIND_COMPLEMENT, NB_KIND_CATEGORICAL,
    NB_BLOCK_CATEGORIES, NB_GAUSSIAN_PARAM_HEAD,
    NB_DISCRETE_PARAM_HEAD, NB_BLOCK_THETA, NB_BLOCK_VAR, NB_BLOCK_CONST,
    NB_BLOCK_CLASS_COUNT, NB_BLOCK_CLASS_PRIOR, NB_BLOCK_RAW_VAR, NB_BLOCK_LOG_PROB, NB_BLOCK_LOG_PRIOR,
    NB_BLOCK_FEATURE_COUNT, NB_BLOCK_W, NB_BLOCK_BIAS,
    NB_ROUTE_OUT, NB_ROUTE_SCRATCH, NB_ROUTE_RANGES, NB_ROUTE_DEV_STORE, NB_ROUTE_TAKE_ROWS, NB_ROUTE_PROBA64,
    NB_ROUTE_CLASS_ONEPASS, NB_ROUTE_NB_ONEPASS, NB_ROUTE_CSR, NB_ROUTE_CSR_DENSE, naive_bayes_kind_published,
    NB_IMPORT_SCORED,
)
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE, MEMBER_F64,
)


def _route(model: PythonObject, mode: PythonObject, context: PythonObject,
    mut owner: MemberOwner) raises:
    """The x_prep image the estimator's own fit selects for `mode`, as the
    member's route: its transport entry, its capabilities and mode bits."""
    var entries = cls_selection(model, mode, context)
    var image = cls_image_plan(model, entries)
    var flags = 0
    if image.has_out:
        flags |= NB_ROUTE_OUT
    if image.has_scratch:
        flags |= NB_ROUTE_SCRATCH
    # TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch
    if image.has_ranges:
        flags |= NB_ROUTE_RANGES
    if image.dev_store:
        flags |= NB_ROUTE_DEV_STORE
    if image.take_rows:
        flags |= NB_ROUTE_TAKE_ROWS
    if cls_entry(mode, "x_prep_proba64", context) is not None:
        flags |= NB_ROUTE_PROBA64
    if (idn_fam(mode, context) & IDN_CLASS_ONEPASS) != 0:
        flags |= NB_ROUTE_CLASS_ONEPASS
    var idn_words = idn_int(mode, context)
    if (idn_words & IDN_NB_ONEPASS) != 0:
        flags |= NB_ROUTE_NB_ONEPASS
    # The CSR route of MultinomialNB / ComplementNB (the door's
    # `_csr_route_ready` and `csr_dense_x` probes, read once per route here,
    # per sparse call there): IDENTICAL from the same idn_int word, FAST one
    # entry lookup.
    if String(mode) == "identical":
        if (idn_words & IDN_NB_CSR) != 0:
            flags |= NB_ROUTE_CSR
        if (idn_words & IDN_NB_CSR_DENSE) != 0:
            flags |= NB_ROUTE_CSR_DENSE
    elif String(mode) == "fast" and cls_entry(mode, "x_prep_nb_csr_fit", context) is not None:
        flags |= NB_ROUTE_CSR
    # The image words of the transport entry: the member table key the
    # x_prep images publish this family under.
    var vendor = entry_ref_vendor(image.key)
    var route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    route.mode = entry_ref_mode(image.key)
    route.vendor = vendor
    route.entry = image.key
    route.flags = flags
    owner.plan.route = route
    owner.pins = entries


def naive_bayes_member_route(model: PythonObject, mode: PythonObject, context: PythonObject,
    mut owner: MemberOwner) raises:
    """`_route` for a caller that holds its own words: the public GaussianNB
    door (providers/python/gnb_member_public_door.mojo), whose queries select
    the image of the fitted `numeric_mode_` and whose fit the requested one."""
    _route(model, mode, context, owner)


def _kind_name(kind: Int) -> String:
    if kind == NB_KIND_MULTINOMIAL:
        return String("MultinomialNB")
    if kind == NB_KIND_BERNOULLI:
        return String("BernoulliNB")
    if kind == NB_KIND_COMPLEMENT:
        return String("ComplementNB")
    if kind == NB_KIND_CATEGORICAL:
        return String("CategoricalNB")
    return String("GaussianNB")


def _admit_discrete(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    mut owner: MemberOwner) raises:
    """The discrete kinds: the parameter words (`naive_bayes_discrete_words`),
    then the process mode its fit runs in."""
    var words = naive_bayes_discrete_words(model, fields, kind, context)
    _route(model, cls_mode(context), context, owner)
    owner.plan.params = words^


def naive_bayes_discrete_words(model: PythonObject, fields: PythonObject, kind: Int,
    context: PythonObject, classes: Int = -1, alpha_checked: Float64 = 0.0, who: String = "") raises -> List[Float64]:
    """The parameter words of a discrete kind (core/naive_bayes_member.mojo),
    after the door's alpha and class prior checks (`_check_alpha`,
    `given_priors`). Read per fit and partial_fit, as the door read them.

    The public doors (dnb / cat_member_public_door.mojo) call it where the old
    door read these parameters (f2ed0dbf1e bindings/prep_classify_native_door.mojo
    `_fit_counts` :641-645, `_dnb_partial_fit` :788-799, `_cat_fit_programs`
    :884): after X, y and the weights, with `classes` the class count (the
    old `given_priors` count check BEFORE its value check), `alpha_checked`
    the alpha they refused first (`_check_alpha`, not read again) and `who`
    the model's class name (the old `cls_name(model)` of the alpha and prior
    words; CategoricalNB's prior words named the class literally).
    BernoulliNB's `binarize` is read before the prior, as `_fit_counts` read
    it. A meta admission passes neither (`classes` -1: the member makes the
    count check against the class count)."""
    var nk = prep_keys()
    var name = who if who != "" else _kind_name(kind)
    var alpha = alpha_checked if alpha_checked > 0.0 else nb_alpha(fields, name, context)
    var has_threshold = False
    var threshold = 0.0
    if kind == NB_KIND_BERNOULLI and py_item(fields, nk[].k_binarize) is not None:
        has_threshold = True
        threshold = cls_float(py_item(fields, nk[].k_binarize))
    var prior_name = String("CategoricalNB") if kind == NB_KIND_CATEGORICAL else name
    var priors = List[Float64]()
    var given = py_get(fields, nk[].k_class_prior)
    if given is not None:
        if classes >= 0:
            priors = given_priors(given, classes, prior_name, False, context)
        else:
            priors = float_list(given, context)
            if len(priors) == 0:
                raise Error("mojolearn: " + prior_name + ": number of priors must match number of classes")
            check_priors(priors, prior_name, False)
    # TOMBSTONE: MOJOLEARN_XPREP_BLOCKED (unmeasured run-time arm; the blocked folds are the only route where the image has them) deleted 2026-12-02 by lane/owed-deletions; code recoverable at f40496d988.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XPREP_BLOCKED.patch
    # CategoricalNB's min_categories (the door's `_cat_fit_programs` reads it per fit): None, one integer for
    # every feature, or a list whose length its fit checks.
    var min_mode = 0
    var min_value = 0.0
    var mins = List[Float64]()
    if kind == NB_KIND_CATEGORICAL:
        var mc = py_item(fields, nk[].k_min_categories)
        if mc is not None:
            if Bool(py=py_call(native_loaded_module("builtins").isinstance, mc, py_item(context, nk[].k_integral_type))):
                min_mode = 1
                min_value = Float64(Int(py=py_call(builtin_types()[].t_int, mc)))
            else:
                min_mode = 2
                var listed = float_list(mc, context)
                for j in range(len(listed)):  # driver-loop: over a user parameter list (feature-count sized)
                    mins.append(Float64(Int(listed[j])))
    var words = List[Float64](length=NB_DISCRETE_PARAM_HEAD + len(priors) + len(mins), fill=0.0)
    words[0] = Float64(kind)
    words[1] = alpha
    words[2] = 1.0
    words[3] = 1.0 if xprep_r3("work") else 0.0
    words[4] = Float64(len(priors))
    words[5] = 1.0 if Bool(py=py_item(fields, nk[].k_fit_prior)) else 0.0
    if kind == NB_KIND_CATEGORICAL:
        words[6] = Float64(min_mode)
        words[7] = min_value
        words[8] = Float64(len(mins))
        for j in range(len(mins)):  # driver-loop: over a user parameter list (feature-count sized)
            words[NB_DISCRETE_PARAM_HEAD + len(priors) + j] = mins[j]
    if has_threshold:
        words[6] = 1.0
        words[7] = threshold
    if kind == NB_KIND_COMPLEMENT and Bool(py=py_item(fields, nk[].k_norm)):
        words[8] = 1.0
    for i in range(len(priors)):  # driver-loop: over the user prior list (class-count sized)
        words[NB_DISCRETE_PARAM_HEAD + i] = priors[i]
    return words^


def naive_bayes_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator. False: this class has no member entry yet."""
    if not naive_bayes_kind_published(kind):
        return False
    if kind != NB_KIND_GAUSSIAN:
        _admit_discrete(model, fields, kind, context, owner)
        return True
    var nk = prep_keys()
    gnb_refuse(fields, context)
    # TOMBSTONE: MOJOLEARN_XPREP_BLOCKED (unmeasured run-time arm; the blocked folds are the only route where the image has them) deleted 2026-12-02 by lane/owed-deletions; code recoverable at f40496d988.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XPREP_BLOCKED.patch
    _route(model, cls_requested_mode(fields, context), context, owner)
    var priors = List[Float64]()
    if py_item(fields, nk[].k_priors) is not None:
        priors = float_list(py_item(fields, nk[].k_priors), context)
        if len(priors) == 0:
            raise Error("mojolearn: GaussianNB: number of priors must match number of classes")
        check_priors(priors, "GaussianNB", True)
    var words = List[Float64](length=NB_GAUSSIAN_PARAM_HEAD + len(priors), fill=0.0)
    words[0] = Float64(NB_KIND_GAUSSIAN)
    words[1] = cls_float(py_item(fields, nk[].k_var_smoothing))
    words[2] = 1.0
    words[3] = 1.0 if xprep_r3("work") else 0.0
    words[4] = Float64(len(priors))
    for i in range(len(priors)):  # driver-loop: over the user prior list (class-count sized)
        words[NB_GAUSSIAN_PARAM_HEAD + i] = priors[i]
    owner.plan.params = words^
    return True


def _export(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _cat_blocks(view: MemberMatrix, d: Int, K: Int, cmax: Int, ncat: List[Int], context: PythonObject) raises -> PythonObject:
    """The door's `_cat_blocks` from a member view: per feature j, the (K, ncat[j]) float32 block of the
    (d, K, cmax) table."""
    var out = Python.list()
    for j in range(d):  # driver-loop: over the feature columns (model structure)
        var block = (classical_typed(Python.tuple(K, ncat[j]), "<f4", context["output_context"]) if ncat[j] > 0
                     else classical_wrap_array(native_array_empty("f"), Python.tuple(K, 0), "<f4", "C",
                                               context["output_context"]))
        if ncat[j] > 0:
            var dest = f32_ptr(Int(py=classical_address(block)))
            for k in range(K):  # driver-loop: over the classes (model structure)
                unsafe_memcpy(dest=dest + k * ncat[j], src=f32_ptr(view.data) + (j * K + k) * cmax, count=ncat[j])
            _ = block  # keep the Python object alive through the copies above
        _ = py_call(out.append, block)
    return out


def _cat_pack(plan: MemberPlan, mut call: MemberCall, fields: PythonObject, d: Int, K: Int, cmax: Int,
              mode_word: String, context: PythonObject) raises:
    """PACK of CategoricalNB: the fitted attributes the door's `_cat_fit_programs` writes."""
    var categories = _export(plan, call, NB_BLOCK_CATEGORIES)
    var counts = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=categories.data)
    var ncat = List[Int](capacity=d)
    for j in range(d):  # driver-loop: over the feature columns (model structure)
        ncat.append(Int(counts[j]))
    var cc = _export(plan, call, NB_BLOCK_FEATURE_COUNT)
    py_setitem(fields, "_cc", _array(cc, False, context))
    py_setitem(fields, "category_count_", _cat_blocks(cc, d, K, cmax, ncat, context))
    var n_categories = classical_typed(Python.tuple(d), "<i8", context["output_context"])
    var cp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(n_categories)))
    for j in range(d):  # driver-loop: over the feature columns (model structure)
        cp[j] = Int64(ncat[j])
    _ = n_categories  # keep the Python object alive through the writes above
    py_setitem(fields, "n_categories_", n_categories)
    var flp = _export(plan, call, NB_BLOCK_LOG_PROB)
    py_setitem(fields, "_flp", _array(flp, False, context))
    py_setitem(fields, "_cmax", PythonObject(cmax))
    py_setitem(fields, "feature_log_prob_", _cat_blocks(flp, d, K, cmax, ncat, context))
    py_setitem(fields, "class_count_", _array(_export(plan, call, NB_BLOCK_CLASS_COUNT), False, context))
    py_setitem(fields, "class_log_prior_", _array(_export(plan, call, NB_BLOCK_LOG_PRIOR), False, context))
    py_setitem(fields, "numeric_mode_", PythonObject(mode_word))
    py_setitem(fields, "n_features_in_", PythonObject(d))
    py_setitem(fields, "_mojolearn_fitted", True)


def _array(view: MemberMatrix, matrix: Bool, context: PythonObject) raises -> PythonObject:
    # The fitted attribute type of the door's `ClsProg.get`: a float32
    # C-ordered Array, (rows, cols) or (cols,).
    var count = view.rows * view.cols
    var value = (classical_typed(Python.tuple(view.rows, view.cols), "<f4", context["output_context"]) if matrix
                 else f32_array(count, context))
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(value))), src=f32_ptr(view.data), count=count)
    return value


def naive_bayes_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the door's fit does (`_gnb_publish`, `_params`)."""
    if not naive_bayes_kind_published(plan.kind):
        raise Error("ValueError: mojolearn: NaiveBayes member kind " + String(plan.kind) + " is not published")
    var call = MemberCall(plan.route, state)
    var scalars = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars.data)
    var d = Int(words[0])
    # The mode word the fit ran in: the route's image word.
    var mode_word = String("identical") if plan.route.mode == 1 else String("fast")
    if plan.kind == NB_KIND_CATEGORICAL:
        _cat_pack(plan, call, fields, d, Int(words[1]), Int(words[2]), mode_word, context)
        return
    if plan.kind != NB_KIND_GAUSSIAN:
        # the door's `_params` (`_finish_counts`)
        py_setitem(fields, "class_count_", _array(_export(plan, call, NB_BLOCK_CLASS_COUNT), False, context))
        py_setitem(fields, "feature_count_", _array(_export(plan, call, NB_BLOCK_FEATURE_COUNT), True, context))
        py_setitem(fields, "class_log_prior_", _array(_export(plan, call, NB_BLOCK_LOG_PRIOR), False, context))
        py_setitem(fields, "numeric_mode_", PythonObject(mode_word))
        py_setitem(fields, "n_features_in_", PythonObject(d))
        py_setitem(fields, "feature_log_prob_", _array(_export(plan, call, NB_BLOCK_LOG_PROB), True, context))
        if plan.kind == NB_KIND_BERNOULLI:
            py_setitem(fields, "_w", _array(_export(plan, call, NB_BLOCK_W), True, context))
            py_setitem(fields, "_bias", _array(_export(plan, call, NB_BLOCK_BIAS), False, context))
        py_setitem(fields, "_mojolearn_fitted", True)
        return
    var epsilon = words[2]
    py_setitem(fields, "theta_", _array(_export(plan, call, NB_BLOCK_THETA), True, context))
    py_setitem(fields, "var_", _array(_export(plan, call, NB_BLOCK_VAR), True, context))
    py_setitem(fields, "class_count_", _array(_export(plan, call, NB_BLOCK_CLASS_COUNT), False, context))
    py_setitem(fields, "class_prior_", _array(_export(plan, call, NB_BLOCK_CLASS_PRIOR), False, context))
    py_setitem(fields, "epsilon_", PythonObject(epsilon))
    py_setitem(fields, "_const", _array(_export(plan, call, NB_BLOCK_CONST), False, context))
    py_setitem(fields, "_raw_var", _array(_export(plan, call, NB_BLOCK_RAW_VAR), True, context))
    py_setitem(fields, "numeric_mode_", PythonObject(mode_word))
    py_setitem(fields, "n_features_in_", PythonObject(d))
    py_setitem(fields, "_mojolearn_fitted", True)


def _import(plan: MemberPlan, mut call: MemberCall, fields: PythonObject, name: String, block: Int, rows: Int,
    cols: Int, context: PythonObject) raises:
    var who = _kind_name(plan.kind)
    if not py_contains(fields, PythonObject(name)):
        raise Error("NotFittedError: this " + who + " member needs its fitted " + name)
    var value = f32_input(fields[PythonObject(name)], context)
    if Int(py=value.size) != rows * cols:
        raise Error("ValueError: " + who + " " + name + " does not hold its fitted size")
    call.block = block
    call.flags = 0
    call.x = MemberMatrix(Int(py=classical_address(value)), rows, cols)
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    _ = value  # the member copied the words in before the buffer is released


def naive_bayes_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of `model`.
    The caller frees it (`member_free`)."""
    if not naive_bayes_kind_published(plan.kind):
        raise Error("ValueError: mojolearn: NaiveBayes member kind " + String(plan.kind) + " is not published")
    var who = _kind_name(plan.kind)
    if plan.kind == NB_KIND_CATEGORICAL:
        return _cat_state(plan, fields, context)
    var gaussian = plan.kind == NB_KIND_GAUSSIAN
    # the block whose size is the class count
    var sized = String("_const") if gaussian else String("class_log_prior_")
    if (not py_contains(fields, "n_features_in_") or not py_contains(fields, PythonObject(sized))
            or (gaussian and not py_contains(fields, "epsilon_"))):
        raise Error("NotFittedError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using this estimator.")
    var bi = builtin_types()
    if py_type(fields["n_features_in_"]) is not bi[].t_int:
        raise Error("TypeError: " + who + " n_features_in_ must be a native integer")
    var d = Int(py=fields["n_features_in_"])
    var K = Int(py=f32_input(fields[PythonObject(sized)], context).size)
    if d < 1 or K < 1:
        raise Error("ValueError: " + who + " does not hold a fitted state")
    var scalars: List[Float64] = [Float64(d), Float64(K)]
    if gaussian:
        scalars.append(cls_float(fields["epsilon_"]))
    var call = member_new(plan)
    try:
        if gaussian:
            _import(plan, call, fields, "theta_", NB_BLOCK_THETA, K, d, context)
            _import(plan, call, fields, "var_", NB_BLOCK_VAR, K, d, context)
            _import(plan, call, fields, "_const", NB_BLOCK_CONST, 1, K, context)
            _import(plan, call, fields, "class_count_", NB_BLOCK_CLASS_COUNT, 1, K, context)
            _import(plan, call, fields, "class_prior_", NB_BLOCK_CLASS_PRIOR, 1, K, context)
            _import(plan, call, fields, "_raw_var", NB_BLOCK_RAW_VAR, K, d, context)
        else:
            _import(plan, call, fields, "feature_log_prob_", NB_BLOCK_LOG_PROB, K, d, context)
            _import(plan, call, fields, "class_log_prior_", NB_BLOCK_LOG_PRIOR, 1, K, context)
            _import(plan, call, fields, "feature_count_", NB_BLOCK_FEATURE_COUNT, K, d, context)
            _import(plan, call, fields, "class_count_", NB_BLOCK_CLASS_COUNT, 1, K, context)
            if plan.kind == NB_KIND_BERNOULLI:
                _import(plan, call, fields, "_w", NB_BLOCK_W, K, d, context)
                _import(plan, call, fields, "_bias", NB_BLOCK_BIAS, 1, K, context)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


# ---------------------------------------------------------------------------------------------------------------
# THE QUERY IMPORT (wave 6 lane ANB): the public predict / predict_proba / predict_log_proba / joint / score hold
# misses (providers/python/gnb_member_public_door.mojo `_gnb_hold`, dnb_member_public_door.mojo `_dnb_hold`,
# cat_member_public_door.mojo `_cat_hold`). The old scoring (f2ed0dbf1e bindings/prep_classify_native_door.mojo
# `_base_scores` :287-318, `_score_attrs` :155-199, CategoricalNB's `_score_refusals` / `_ncat_address` :218-253)
# read per call: K = len(classes_), the width check's n_features_in_, and only the scored blocks (GaussianNB
# theta_, var_, _const; MultinomialNB feature_log_prob_, class_log_prior_; ComplementNB feature_log_prob_ and, with
# one class, class_log_prior_; BernoulliNB _w, _bias (and `binarize`, the hold's key word); CategoricalNB _flp,
# class_log_prior_, _cmax and n_categories_, the last converted from any integer sequence). Before, the import
# (`naive_bayes_member_state`) also required class_count_, class_prior_, _raw_var, epsilon_, feature_count_,
# `_cc` (BernoulliNB also feature_log_prob_ / class_log_prior_), each admitted and size-checked, a native-int
# `_cmax` and an int64 array n_categories_: a model without one of them, or with one the admission refuses (a
# NumPy block holding NaN / -inf), refused every query. Now: the scored blocks as before (the old `_attr`
# admission, `fields[name]`: a missing one raises the old KeyError), every other block imported only when present
# and admissible at its fitted size (NB_IMPORT_SCORED: the state holds it or not; its export answers zero rows and
# the re-point publishes nothing for it), epsilon_ lenient (export only), and, when one is not held, parameter word
# [2] 0.0 in `plan` so a partial_fit never continues from such a state (it imports again with its own words).
# Once per miss; the META import (`naive_bayes_member_state`) is unchanged.


def _optional_view(fields: PythonObject, name: String, rows: Int, cols: Int, context: PythonObject,
    keep: PythonObject) raises -> MemberMatrix:
    """A block the scoring does not read: its admitted float32 words when the field is present and admissible at
    its fitted size (the owner kept in `keep`), else rows 0 (not held). Never a refusal."""
    var source = py_get(fields, PythonObject(name))
    if source is None:
        return MemberMatrix()
    try:
        var value = f32_input(source, context)
        if Int(py=value.size) != rows * cols:
            return MemberMatrix()
        _ = py_call(keep.append, value)
        return MemberMatrix(Int(py=classical_address(value)), rows, cols)
    except:
        return MemberMatrix()


def _scored_view(fields: PythonObject, name: String, who: String, rows: Int, cols: Int, context: PythonObject,
    keep: PythonObject) raises -> MemberMatrix:
    """A block the scoring reads: the old `_attr` admission (`f32_input(fields[name])`, a missing field the
    old KeyError), then the fitted size."""
    var source = fields[PythonObject(name)]
    var value = f32_input(source, context)
    if Int(py=value.size) != rows * cols:
        raise Error("ValueError: " + who + " " + name + " does not hold its fitted size")
    _ = py_call(keep.append, value)
    return MemberMatrix(Int(py=classical_address(value)), rows, cols)


def naive_bayes_query_state(model: PythonObject, fields: PythonObject, context: PythonObject,
    mut plan: MemberPlan) raises -> Int:
    """UNPACK of THE QUERY IMPORT (note above): a new scoring state of `model` for the public queries' hold
    miss. `plan.params[2]` is set to 0.0 when a block the scoring does not read is not held. The caller frees
    the state (`member_free`)."""
    if not naive_bayes_kind_published(plan.kind):
        raise Error("ValueError: mojolearn: NaiveBayes member kind " + String(plan.kind) + " is not published")
    var who = _kind_name(plan.kind)
    var nk = prep_keys()
    if not py_contains(fields, "n_features_in_"):
        raise Error("NotFittedError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using this estimator.")
    var bi = builtin_types()
    if py_type(fields["n_features_in_"]) is not bi[].t_int:
        raise Error("TypeError: " + who + " n_features_in_ must be a native integer")
    var d = Int(py=fields["n_features_in_"])
    var K = len(py_item(fields, nk[].k_classes_))
    if d < 1 or K < 1:
        raise Error("ValueError: " + who + " does not hold a fitted state")
    var keep = Python.list()
    var blocks = List[Int]()
    var views = List[MemberMatrix]()
    var optional_blocks = List[Int]()
    var optional_views = List[MemberMatrix]()
    var scalars: List[Float64] = [Float64(d), Float64(K)]
    var categories = List[Float64]()
    if plan.kind == NB_KIND_GAUSSIAN:
        blocks.append(NB_BLOCK_THETA)
        views.append(_scored_view(fields, "theta_", who, K, d, context, keep))
        blocks.append(NB_BLOCK_VAR)
        views.append(_scored_view(fields, "var_", who, K, d, context, keep))
        blocks.append(NB_BLOCK_CONST)
        views.append(_scored_view(fields, "_const", who, 1, K, context, keep))
        optional_blocks.append(NB_BLOCK_CLASS_COUNT)
        optional_views.append(_optional_view(fields, "class_count_", 1, K, context, keep))
        optional_blocks.append(NB_BLOCK_CLASS_PRIOR)
        optional_views.append(_optional_view(fields, "class_prior_", 1, K, context, keep))
        optional_blocks.append(NB_BLOCK_RAW_VAR)
        optional_views.append(_optional_view(fields, "_raw_var", K, d, context, keep))
        # epsilon_: an export word only (the re-point does not publish it).
        # Not converted (absent or not a number): 0.0, and the state is marked as not whole (word [2]).
        var epsilon = 0.0
        var epsilon_held = False
        var epsilon_source = py_get(fields, PythonObject("epsilon_"))
        if epsilon_source is not None:
            try:
                epsilon = cls_float(epsilon_source)
                epsilon_held = True
            except:
                epsilon = 0.0
        if not epsilon_held:
            plan.params[2] = 0.0
        scalars.append(epsilon)
    elif plan.kind == NB_KIND_CATEGORICAL:
        # The old `_score_attrs` "cat": `_flp`, class_log_prior_, `_cmax` (Int of the field), then
        # `_ncat_address`'s n_categories_ (its own words, any integer sequence).
        var flp_source = fields[PythonObject("_flp")]
        var flp = f32_input(flp_source, context)
        var prior_source = fields[PythonObject("class_log_prior_")]
        var prior = f32_input(prior_source, context)
        var cmax = Int(py=py_item(fields, nk[].k__cmax))
        if cmax < 1:
            raise Error("ValueError: " + who + " does not hold a fitted state")
        if Int(py=flp.size) != d * K * cmax:
            raise Error("ValueError: " + who + " _flp does not hold its fitted size")
        _ = py_call(keep.append, flp)
        blocks.append(NB_BLOCK_LOG_PROB)
        views.append(MemberMatrix(Int(py=classical_address(flp)), d * K, cmax))
        if Int(py=prior.size) != K:
            raise Error("ValueError: " + who + " class_log_prior_ does not hold its fitted size")
        _ = py_call(keep.append, prior)
        blocks.append(NB_BLOCK_LOG_PRIOR)
        views.append(MemberMatrix(Int(py=classical_address(prior)), 1, K))
        var given = py_item(fields, nk[].k_n_categories_)
        var direct = False
        if py_type(given) is not bi[].t_list and py_type(given) is not bi[].t_tuple:
            direct = (classical_dtype_str(given, context) == "<i8" and Int(py=given.ndim) == 1
                      and Int(py=given.size) == d and classical_c_order(given, context))
        if direct:
            var source = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(given)))
            for j in range(d):  # driver-loop: over the feature columns (model structure)
                categories.append(Float64(source[j]))
        else:
            var counts = float_list(given, context)
            if len(counts) != d:
                raise Error("ValueError: mojolearn: CategoricalNB n_categories_ has " + String(len(counts))
                            + " entries for " + String(d) + " features")
            for j in range(d):  # driver-loop: over the feature columns (model structure)
                categories.append(Float64(Int(counts[j])))
        _ = given  # the counts are read above
        scalars.append(Float64(cmax))
        optional_blocks.append(NB_BLOCK_FEATURE_COUNT)
        optional_views.append(_optional_view(fields, "_cc", d * K, cmax, context, keep))
        optional_blocks.append(NB_BLOCK_CLASS_COUNT)
        optional_views.append(_optional_view(fields, "class_count_", 1, K, context, keep))
    else:
        var bernoulli = plan.kind == NB_KIND_BERNOULLI
        var prior_read = plan.kind == NB_KIND_MULTINOMIAL or (plan.kind == NB_KIND_COMPLEMENT and K == 1)
        if bernoulli:
            blocks.append(NB_BLOCK_W)
            views.append(_scored_view(fields, "_w", who, K, d, context, keep))
            blocks.append(NB_BLOCK_BIAS)
            views.append(_scored_view(fields, "_bias", who, 1, K, context, keep))
            optional_blocks.append(NB_BLOCK_LOG_PROB)
            optional_views.append(_optional_view(fields, "feature_log_prob_", K, d, context, keep))
        else:
            blocks.append(NB_BLOCK_LOG_PROB)
            views.append(_scored_view(fields, "feature_log_prob_", who, K, d, context, keep))
        if prior_read:
            blocks.append(NB_BLOCK_LOG_PRIOR)
            views.append(_scored_view(fields, "class_log_prior_", who, 1, K, context, keep))
        else:
            optional_blocks.append(NB_BLOCK_LOG_PRIOR)
            optional_views.append(_optional_view(fields, "class_log_prior_", 1, K, context, keep))
        optional_blocks.append(NB_BLOCK_FEATURE_COUNT)
        optional_views.append(_optional_view(fields, "feature_count_", K, d, context, keep))
        optional_blocks.append(NB_BLOCK_CLASS_COUNT)
        optional_views.append(_optional_view(fields, "class_count_", 1, K, context, keep))
    for i in range(len(optional_views)):  # driver-loop: over the (at most four) unscored blocks
        if optional_views[i].rows == 0:
            plan.params[2] = 0.0
    var call = member_new(plan)
    try:
        for i in range(len(views)):  # driver-loop: over the (at most three) scored blocks
            call.block = blocks[i]
            call.flags = 0
            call.x = views[i]
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        for i in range(len(optional_views)):  # driver-loop: over the held unscored blocks
            if optional_views[i].rows == 0:
                continue
            call.block = optional_blocks[i]
            call.flags = 0
            call.x = optional_views[i]
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        if plan.kind == NB_KIND_CATEGORICAL:
            call.block = NB_BLOCK_CATEGORIES
            call.flags = 0
            call.x = MemberMatrix(Int(categories.unsafe_ptr()), 1, d, MEMBER_F64)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE | NB_IMPORT_SCORED
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = keep  # the member copied every admitted block's words in before their owners are released
    _ = len(scalars)
    _ = len(categories)
    return call.state


def _cat_state(plan: MemberPlan, fields: PythonObject, context: PythonObject) raises -> Int:
    """UNPACK of a fitted CategoricalNB as a member state: `_flp`, class_log_prior_, `_cc`, class_count_ and
    n_categories_ copied in, with the scalars [n_features_in_, classes, `_cmax`]."""
    var who = String("CategoricalNB")
    var names: List[String] = ["n_features_in_", "class_log_prior_", "_flp", "_cc", "class_count_", "n_categories_",
                               "_cmax"]
    for i in range(len(names)):  # driver-loop: over the fitted attribute names
        if not py_contains(fields, PythonObject(names[i])):
            raise Error("NotFittedError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate "
                        + "arguments before using this estimator.")
    var bi = builtin_types()
    if py_type(fields["n_features_in_"]) is not bi[].t_int:
        raise Error("TypeError: " + who + " n_features_in_ must be a native integer")
    var d = Int(py=fields["n_features_in_"])
    # `_cmax` and n_categories_ as the old partial_fit read them (f2ed0dbf1e bindings/prep_classify_native_door.mojo
    # `_cat_fit_programs` :908-920, `_ncat_address` :218-237): `Int(py=...)` of the field (any integer object) and
    # the counts of any integer sequence of `d` entries (the field's own words when a C-order int64 vector). Before
    # (w7 round 2, R2-SVM) a NumPy-int `_cmax` or an int32 / list n_categories_ (an assigned field) refused this
    # import, so a partial_fit after an unpickle or clone of such a model refused where the old door merged.
    var cmax = Int(py=fields["_cmax"])
    var K = Int(py=f32_input(fields["class_log_prior_"], context).size)
    if d < 1 or K < 1 or cmax < 1:
        raise Error("ValueError: " + who + " does not hold a fitted state")
    var given = fields["n_categories_"]
    var categories = List[Float64](capacity=d)
    var direct = False
    if py_type(given) is not bi[].t_list and py_type(given) is not bi[].t_tuple:
        direct = (classical_dtype_str(given, context) == "<i8" and Int(py=given.ndim) == 1
                  and Int(py=given.size) == d and classical_c_order(given, context))
    if direct:
        var source = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(given)))
        for j in range(d):  # driver-loop: over the feature columns (model structure)
            categories.append(Float64(source[j]))
    else:
        var counts = float_list(given, context)
        if len(counts) != d:
            raise Error("ValueError: mojolearn: CategoricalNB n_categories_ has " + String(len(counts))
                        + " entries for " + String(d) + " features")
        for j in range(d):  # driver-loop: over the feature columns (model structure)
            categories.append(Float64(Int(counts[j])))
    _ = given  # the counts are read above
    var scalars: List[Float64] = [Float64(d), Float64(K), Float64(cmax)]
    var call = member_new(plan)
    try:
        _import(plan, call, fields, "_flp", NB_BLOCK_LOG_PROB, d * K, cmax, context)
        _import(plan, call, fields, "class_log_prior_", NB_BLOCK_LOG_PRIOR, 1, K, context)
        _import(plan, call, fields, "_cc", NB_BLOCK_FEATURE_COUNT, d * K, cmax, context)
        _import(plan, call, fields, "class_count_", NB_BLOCK_CLASS_COUNT, 1, K, context)
        call.block = NB_BLOCK_CATEGORIES
        call.flags = 0
        call.x = MemberMatrix(Int(categories.unsafe_ptr()), 1, d, MEMBER_F64)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    _ = len(categories)
    return call.state
