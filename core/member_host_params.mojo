# SPDX-License-Identifier: Apache-2.0
"""A STATE'S PARAMETERS AND CLASS, ONCE, IN CORE (lane W2-CORE, 2026-12-06; decision (r) of the second wiring pass,
audit-a3-r SHARED NEED 7: "the core owns everything; C is one adapter"). The bodies the C library root held
(capi/mojolearn_core_capi.mojo `_meta_new_named`, `_has_param`, `_sorted_param_names`, the body of
`mojolearn_estimator_set_params`, `_carry_fit`, `_param_value`) moved here unchanged in meaning, so the C library keeps
only its argument checks, the C decoding and the pointer writes, and the Mojo API (mojo_api/member.mojo) calls the same
bodies:

  member_host_meta_new_named(index, e, keys, values)  a META estimator by name: construct stage, its kind's admission,
                                                       the state, its nested fit-stage checks (audit-p3-e1c W-2: a
                                                       search's type is its base's; audit-p3-e0b I: nested checks kept
                                                       for a nested estimator made by name only)
  member_host_set_params(plan, state, record, keys, values)
                                                       scikit-learn's set_params of a state made by name, the fit
                                                       carried over (the C entry's body, the old member state freed)
  member_host_carry_fit(from_plan, from_state, to_plan, to_state, classes)
                                                       every fitted block imported into the new state (the SAVE /
                                                       RESTORE walk)
  member_host_param_value(record, key)                 get_params()[key] (the named value, else the default; Python's
                                                       KeyError words)
  member_host_spec_nested_fit(record, values)          a specification given by handle: its params checked at this
                                                       state's fit stages (audit-p3-n-mixbayes R1-H)
  member_host_lend_specs(values, holder)               a specification copied by its holder at construction: marked,
                                                       so its set_params is refused in words (audit-p3-n-seqss SN2)
  member_host_class(record)                            the Python class name of a state (decision (m):
                                                       mojolearn_estimator_class)

A C-library and Mojo-API module: it imports core/meta_admit_named.mojo, which the Python images never import (so the
Python package's door modules do not reach the META admission through it). Cost: once per construction, set_params,
get_param or class read; nothing here runs on a fit or a call. Serial by nature (one state per call).
"""
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_FREE,
    MEMBER_BLOCK_BY_INDEX, MEMBER_HOME_HOST, MEMBER_IMPORT_DONE,
)
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_ESTIMATOR, SCHEMA_ESTIMATOR_SPEC, SCHEMA_STAGE_CONSTRUCT,
)
from core.member_schema import schema_check_on
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_cache import schema_estimator_ref
from core.member_families import (
    MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_CAUSAL, MEMBER_FAMILY_CONFORMAL, MEMBER_FAMILY_EXPLAIN,
)
# wave 1 (lane wire-core): lane causal's W4 / W7, lane misc-a's W-HOST-1 and W-META-1
from core.member_schema_types import SCHEMA_FITTED_PREFIT, SCHEMA_VALUE_ESTIMATOR_LIST
from core.meta_admit_result import meta_fitted_clone
from core.member_state_table import member_state_mint, member_state_release
from core.meta_admit_causal import meta_admit_causal_release
from core.host_forest_admit import host_forest_serves, host_forest_new_named
from core.ensemble_member import meta_state_view, META_BLOCK_NESTED, META_EXPORT_RELEASE, META_ITERIMP
from core.member_host_door import (
    MemberNamed, member_host_new_named, member_host_new_admitted, member_host_nested_fit, member_host_names,
    member_host_set_params_refusal,
)
# lane AUDIT-W2-CORE: member_host_shape is defined in member_host_surface (member_host_door only imports it); import
# it from its own module, not through another module's import
from core.member_host_surface import member_host_shape
from core.meta_admit import MetaNested, meta_admit_release
from core.meta_admit_named import meta_admit_named
from core.meta_admit_search import meta_admit_search_serves
from core.member_state_table import member_state_find


def member_host_meta_new_named(index: Int, e: SchemaEstimator, keys: List[String],
                               values: List[SchemaValue]) raises -> MemberNamed:
    """A META estimator by name (ABI 9; lane E0's wiring W-3, spec 3.5; moved from capi `_meta_new_named`): the
    construct stage (the reader checks every nested value against the handles the adapter resolved), its kind's
    admission (core/meta_admit_named.mojo: the nested estimators cloned, the admitted plan with its six NEW words), the
    state from that plan (core/member_host_door.mojo `member_host_new_admitted`), a search's role its base's
    (audit-p3-e1c W-2: BaseSearchCV's `_estimator_type`), and each nested estimator's fit-stage checks kept in its record
    (`member_host_nested_fit`, only for a nested estimator made by name: audit-p3-e0b I, the batched forest is index
    -1). Anything that refuses after the admission releases the plan store entry (`meta_admit_release`). Once per META
    construction."""
    schema_check_on(e, keys, values, SCHEMA_STAGE_CONSTRUCT, True)
    var nested = List[MetaNested]()
    var plan = meta_admit_named(e, keys, values, nested)
    var kept = plan.copy()  # the six words name the plan store entry a refusal below must release
    try:
        var made = member_host_new_admitted(index, keys, values, plan^)
        if meta_admit_search_serves(e) and len(nested) == 1 and nested[0].index >= 0:
            made.record.role = schema_estimator_ref(nested[0].index)[].role  # BaseSearchCV's _estimator_type
        for u in range(len(nested)):  # small-loop(the nested estimators of one META, once per construction)
            if nested[u].index >= 0:
                member_host_nested_fit(made.record, nested[u].index, nested[u].keys, nested[u].values)
        return made^
    except error:
        meta_admit_release(kept)
        # lane causal (W7; applied by lane wire-core): admitted causal settings of a construction refused after the
        # admission and before the member's NEW took them (a taken handle is ignored); one compare for other plans
        meta_admit_causal_release(kept)
        raise error^


def member_host_named_state(index: Int, keys: List[String], values: List[SchemaValue]) raises -> MemberNamed:
    """THE construction by name of any estimator: a META's (`member_host_meta_new_named`) or any other's
    (core/member_host_door.mojo `member_host_new_named`). Once per construction."""
    ref e = schema_estimator_ref(index)[]
    # lane misc-a (W-HOST-1; applied by lane wire-core): HostForest's door checks and load tail (one name compare)
    if host_forest_serves(e):
        return host_forest_new_named(index, e, keys, values)
    # lane causal (W4): a causal class is admitted as a META is (its nested models cloned by handle)
    if e.family == MEMBER_FAMILY_ENSEMBLE or e.family == MEMBER_FAMILY_CAUSAL:
        return member_host_meta_new_named(index, e, keys, values)
    if e.family == MEMBER_FAMILY_CONFORMAL or (e.family == MEMBER_FAMILY_EXPLAIN and e.kind <= 2):
        # lane misc-a (W-META-1; applied by lane wire-core): the conformal classes and the explainers clone their
        # nested estimator at construction (`_nested_clones`) and receive the CLONE's handle bits in the NEW word its
        # param packs ({"word": k}, WORD_BITS: the reader's `_put_handle`); the member owns the clone and frees it at
        # its FREE. Two compares for every other family
        var clones = List[Int]()
        var cloned = _nested_clones(e, keys, values, clones)
        try:
            return member_host_new_named(index, keys, cloned)
        except error:
            for k in range(len(clones)):  # small-loop(the clones of one construction: one)
                _free_clone(clones[k])
            raise error^
    return member_host_new_named(index, keys, values)


def _nested_clones(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                   mut clones: List[Int]) raises -> List[SchemaValue]:
    """The values with each nested ESTIMATOR handle replaced by its CLONE's (lane misc-a W-META-1): a param marked
    prefit (C53 "prefit", or an explainer's model) a fitted clone (core/meta_admit_result.mojo `meta_fitted_clone`: the
    blocks copied once), any other an unfitted one made by name from the nested record's values (a leaf estimator's
    construction: `member_host_new_named`, then the one mint). The clones' handles are appended to `clones` (the caller
    frees them on a refusal; the member owns them after). Once per construction; one compare per value otherwise."""
    var out = values.copy()
    for k in range(len(values)):  # small-loop(the given values)
        if ((values[k].kind != SCHEMA_VALUE_ESTIMATOR and values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST)
                or len(values[k].handles) == 0):
            continue
        if values[k].kind == SCHEMA_VALUE_ESTIMATOR_LIST and e.family != MEMBER_FAMILY_CONFORMAL:
            continue  # misc-a2 W-META-LIST: only the conformal list ([lower, upper, median]) is cloned here
        var marked = e.family == MEMBER_FAMILY_EXPLAIN
        for j in range(len(e.params)):  # small-loop(the estimator's parameters)
            if e.params[j].name == keys[k] and (e.params[j].est_prefit or e.params[j].est_fitted == SCHEMA_FITTED_PREFIT):
                marked = True
        for h in range(len(values[k].handles)):  # small-loop(the nested states of one value: one, or three)
            var src = member_state_find(Int(values[k].handles[h]))
            if not src[].record.named():
                raise Error("ValueError: mojolearn core C API: " + e.name + "." + keys[k] + " names a state made by "
                    + "mojolearn_member_new; make it by name")
            # misc-a2 W-META-2 (lane integ2): a conformal class's copy is FITTED when its source is (prefit=True
            # reads it as it is; prefit=False fits a copy again at fit), else made by name unfitted
            var prefit = src[].record.fitted if e.family == MEMBER_FAMILY_CONFORMAL else marked
            var handle: Int
            if prefit:
                try:
                    handle = meta_fitted_clone(src[].record.index, src[].record.keys, src[].record.values, src[].plan,
                                               src[].state, src[].record.labels)
                except error:
                    if e.family != MEMBER_FAMILY_EXPLAIN or e.kind > 2:
                        raise error^
                    # misc-a2 W-META-3 (lane integ2): a model CONSTRUCTED fitted (ImportedTreeModel, HostGBDT,
                    # HostForest: predict_only) has no blocks to copy: its copy is a new load of the same model, by name
                    # from its record (fitted by its construction). The two leaf constructions are called directly:
                    # `member_host_named_state` would recurse into this function (AGENTS.md part 6: no mutual recursion)
                    var model_index = src[].record.index
                    var model_keys = src[].record.keys.copy()
                    var model_values = src[].record.values.copy()
                    ref model_e = schema_estimator_ref(model_index)[]
                    var again: MemberNamed
                    if host_forest_serves(model_e):
                        again = host_forest_new_named(model_index, model_e, model_keys, model_values)
                    else:
                        again = member_host_new_named(model_index, model_keys, model_values)
                    var kept = MemberSchemaRecord()
                    swap(kept, again.record)
                    handle = member_state_mint(again.plan.copy(), again.state, kept^)
            else:
                var made = member_host_new_named(src[].record.index, src[].record.keys, src[].record.values)
                var record = MemberSchemaRecord()
                swap(record, made.record)
                if len(src[].record.kept_arrays) > 0:
                    record.keep_arrays_of(src[].record)  # lane wire-core3: a keep:false copied array, one reference more
                handle = member_state_mint(made.plan.copy(), made.state, record^)
            clones.append(handle)
            out[k].handles[h] = Int64(handle)
            if h == 0:
                out[k].integer = Int64(handle)
    return out^


def member_host_nested_clones(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                              mut clones: List[Int]) raises -> List[SchemaValue]:
    """`_nested_clones` for the owner of the state table's construction (core/member_state_ops.mojo: a CAUSAL state's
    own copies of its nested models, lane wire-core2). Once per such construction."""
    return _nested_clones(e, keys, values, clones)


def _free_clone(handle: Int):
    """A clone of a refused construction freed (its member FREE, its entry released); never raises."""
    try:
        var entry = member_state_find(handle)
        var call = MemberCall(entry[].plan.route, entry[].state)
        _ = member_call(entry[].plan.member, MEMBER_OP_FREE, call)
        member_state_release(handle)
    except:
        pass


def _has_param(e: SchemaEstimator, name: String) -> Bool:
    """Whether `name` is one of `e`'s parameters. Once per set_params key."""
    for j in range(len(e.params)):  # small-loop(the estimator's parameters)
        if e.params[j].name == name:
            return True
    return False


def _sorted_param_names(e: SchemaEstimator) -> String:
    """Python's repr of sorted(get_params()) ("['a', 'b']"), for set_params' refusal only."""
    var names = List[String](capacity=len(e.params))
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per refusal)
        var name = e.params[j].name.copy()
        var at = len(names)
        names.append(name.copy())
        while at > 0 and name < names[at - 1]:  # small-loop(insertion sort of a handful of names)
            names[at] = names[at - 1].copy()
            at -= 1
        names[at] = name^
    var text = String("[")
    for j in range(len(names)):  # small-loop(the sorted names)
        if j > 0:
            text += ", "
        text += "'" + names[j] + "'"
    return text + "]"


def member_host_set_params(mut plan: MemberPlan, mut state: Int, mut record: MemberSchemaRecord, keys: List[String],
                           values: List[SchemaValue]) raises:
    """scikit-learn's set_params of a state made by name (spec 3.3; the C entry's body, moved: decision (r)): the named
    values replace or join the state's own, and the state is made again from them (its construct-stage checks, its
    methods' availability and, for a meta-estimator, its admission); the owner's handle stays the same (`plan`, `state`
    and `record` are the owner's, replaced in place). A FITTED state keeps its fit, as scikit-learn's does: the fitted
    blocks are carried into the new state by the export-by-index / import walk (`member_host_carry_fit`; its labels and
    fitted shape with them); where the member refuses the carry, refused in words and the state left as it was. Refused
    in words: a nested `a__b` key (the meta-estimators' kind lanes), a GP kernel's set_params and a specification its
    holder copied (`member_host_set_params_refusal`). Another library's parameter names (a GBDT's CatBoost / XGBoost /
    LightGBM spellings) are mapped onto the class's first. The old member state is FREED here (its META plan store
    entry released). Once per set_params."""
    if not record.named():
        raise Error("ValueError: mojolearn core C API: set_params reads the schema: the state was made by "
            + "mojolearn_member_new, not by name")
    var spec_refusal = member_host_set_params_refusal(record)
    if spec_refusal.byte_length() > 0:
        raise Error(spec_refusal)
    ref schema = schema_estimator_ref(record.index)[]
    var given_keys = keys.copy()
    var given_values = values.copy()
    # the other libraries' spellings onto the class's parameters, before the parameter check (nothing for a family
    # without such names)
    member_host_names(schema, given_keys, given_values)
    for i in range(len(given_keys)):  # small-loop(the given parameters, once per call)
        # scikit-learn's BaseEstimator.set_params: the name before "__" must be a parameter, else its ValueError (the
        # Python package's words, bindings/mojolearn/tests/test_native_full_reset_params.py:97)
        var cut = given_keys[i].find("__")
        var head = String(given_keys[i][byte=0:cut]) if cut >= 0 else given_keys[i].copy()
        if not _has_param(schema, head):
            raise Error("ValueError: Invalid parameter '" + head + "' for estimator " + schema.name
                + ". Valid parameters are: " + _sorted_param_names(schema) + ".")
        if cut >= 0:
            raise Error("NotImplementedError: mojolearn core C API: set_params of a nested estimator's parameter ("
                + given_keys[i] + ") is not served by the C path yet (c_pending: the meta-estimators' kind lanes);"
                + " make the nested estimator with the value and the meta-estimator again")
    var fitted = True
    var classes = 0
    try:
        var shape = member_host_shape(plan, state, record.mask, record.kind, record.fitted_shape)
        classes = shape[2]
    except:
        fitted = False
    var merged_keys = record.keys.copy()
    var merged_values = record.values.copy()
    for i in range(len(given_keys)):  # small-loop(the given parameters, once per call)
        var at = -1
        for k in range(len(merged_keys)):  # small-loop(the state's named values)
            if merged_keys[k] == given_keys[i]:
                at = k
        if at >= 0:
            merged_values[at] = given_values[i].copy()
        else:
            merged_keys.append(given_keys[i].copy())
            merged_values.append(given_values[i].copy())
    var made = member_host_named_state(record.index, merged_keys, merged_values)
    if fitted:
        # the fit goes with the state: the new state imports every fitted block of the old one; a refusal frees the new
        # state and leaves the old one as it was
        try:
            member_host_carry_fit(plan, state, made.plan, made.state, classes)
        except error:
            var unmade = MemberCall(made.plan.route, made.state)
            try:
                _ = member_call(made.plan.member, MEMBER_OP_FREE, unmade)
            except:
                pass
            meta_admit_release(made.plan)
            raise Error("NotImplementedError: mojolearn core C API: set_params of a fitted " + record.name
                + " cannot carry its fit into the new parameters (" + String(error) + "); set the parameters "
                + "before fit, or fit again after making it with them")
        if plan.family == MEMBER_FAMILY_ENSEMBLE and plan.kind != META_ITERIMP:
            # the carried nested states are the new state's now: the old state lets go of them (META_EXPORT_RELEASE,
            # THE NESTED ADOPTION) so its FREE below does not free them (lane META-SAVE)
            var held = meta_state_view(state)
            for u in range(len(held.states)):  # small-loop(the nested states of one META, once per set_params)
                var release = MemberCall(plan.route, state)
                release.block = META_BLOCK_NESTED
                release.flags = META_EXPORT_RELEASE
                release.classes = u
                _ = member_call(plan.member, MEMBER_OP_EXPORT, release)
        # what the fit kept beside the blocks: its labels and fitted shape (and its call-stage refusal)
        made.record.labels = record.labels.copy()
        made.record.fitted_shape = record.fitted_shape.copy()
        made.record.call_refusal = record.call_refusal.copy()
        made.record.fitted = True
    # the old member state goes (its META plan store entry with it), the new one takes the owner's place: the caller's
    # handle and its holders stay
    var old = MemberCall(plan.route, state)
    try:
        _ = member_call(plan.member, MEMBER_OP_FREE, old)
    except:
        pass  # the new state is made; the old member's refusal has no state to report on
    meta_admit_release(plan)
    plan = made.plan.copy()
    state = made.state
    swap(record, made.record)
    # what the caller gave the old record beside its values (a search's grid and folds: audit-p3-e1c A5)
    record.carry_given(made.record)


def member_host_carry_fit(from_plan: MemberPlan, from_state: Int, to_plan: MemberPlan, to_state: Int,
                          classes: Int) raises:
    """Every fitted block of `from_state` imported into `to_state` (the header's SAVE / RESTORE walk: export by index,
    import by the name it answers, the last with MEMBER_IMPORT_DONE and the class count). Each block is copied once by
    the member's IMPORT; nothing else is read. Once per set_params of a fitted state; serial by nature (one member
    state, one block after the other)."""
    var count = MemberCall(from_plan.route, from_state)
    count.block = 0
    count.flags = MEMBER_BLOCK_BY_INDEX
    _ = member_call(from_plan.member, MEMBER_OP_EXPORT, count)
    var n = count.out_cols
    if n <= 0:
        raise Error("RuntimeError: mojolearn core C API: the fitted state exports no block to carry")
    for i in range(n):  # small-loop(the fitted blocks of one state)
        var exported = MemberCall(from_plan.route, from_state)
        exported.block = i
        exported.flags = MEMBER_BLOCK_BY_INDEX
        _ = member_call(from_plan.member, MEMBER_OP_EXPORT, exported)
        var view = exported.dst
        if view.given() and view.home != MEMBER_HOME_HOST:
            raise Error("RuntimeError: mojolearn core C API: block " + String(exported.block) + " is exported off the host")
        if view.rows > 0 and (view.stride != view.cols or view.offset != 0):
            raise Error("RuntimeError: mojolearn core C API: block " + String(exported.block) + " is not a dense "
                + "row-major view (stride " + String(view.stride) + ")")
        var into = MemberCall(to_plan.route, to_state)
        into.block = exported.block  # the name to import it under
        into.flags = MEMBER_IMPORT_DONE if i == n - 1 else 0
        into.classes = classes
        into.x = MemberMatrix(view.data, view.rows, view.cols, view.dtype)
        _ = member_call(to_plan.member, MEMBER_OP_IMPORT, into)


def member_host_param_value(record: MemberSchemaRecord, key: String) raises -> SchemaValue:
    """get_params()[key] of a state made by name: the value it was made (or set_params) with, else the parameter's
    default; an unknown key refused with Python's KeyError words. Once per read."""
    if not record.named():
        raise Error("ValueError: mojolearn core C API: get_params reads the schema: the state was made by "
            + "mojolearn_member_new, not by name")
    for k in range(len(record.keys)):  # small-loop(the state's named values, once per call)
        if record.keys[k] == key:
            return record.values[k].copy()
    ref e = schema_estimator_ref(record.index)[]
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per call)
        if e.params[j].name == key:
            return e.params[j].default_value.copy()
    raise Error("KeyError: '" + key + "'")


def member_host_spec_nested_fit(mut record: MemberSchemaRecord, values: List[SchemaValue]) raises:
    """Each ESTIMATOR value of role spec (MCMC's sampler, a sampler's model): its schema index and named values kept for
    THIS state's fit stages (core/member_host_door.mojo `member_host_nested_fit`, `_nested_stage`), then the
    specification's own kept ones, as Python reads them at that fit (audit-p3-n-mixbayes R1-H); a copy of the named
    values: the caller may free the handle at once. The owner calls it after the construction. Once per construction;
    a state given no estimator value pays one pass over its values' kinds."""
    for i in range(len(values)):  # small-loop(the named values of one construction)
        if values[i].kind != SCHEMA_VALUE_ESTIMATOR or len(values[i].nested) == 0 or len(values[i].handles) == 0:
            continue
        if values[i].nested[0].role != SCHEMA_ESTIMATOR_SPEC:
            continue
        var entry = member_state_find(Int(values[i].handles[0]))
        ref spec = entry[].record
        member_host_nested_fit(record, spec.index, spec.keys, spec.values)
        for n in range(len(spec.nested_index)):  # small-loop(the specification's own kept specifications)
            record.nested_index.append(spec.nested_index[n])
            record.nested_stages.append(spec.nested_stages[n])
            record.nested_keys.append(spec.nested_keys[n].copy())
            record.nested_values.append(spec.nested_values[n].copy())


def member_host_lend_specs(values: List[SchemaValue], holder: String):
    """A specification given by handle to a holder that copies it now (a ParticleFilter's model, a GP kernel): its own
    state is marked (`record.lent_to`), so its later set_params is refused in words (audit-p3-n-seqss SN2 (c): it was
    silently ignored). The owner calls it after the construction. Once per construction."""
    for i in range(len(values)):  # small-loop(the given values, once per construction)
        if (values[i].kind == SCHEMA_VALUE_ESTIMATOR and len(values[i].nested) > 0
                and values[i].nested[0].role == SCHEMA_ESTIMATOR_SPEC):
            try:
                var lent = member_state_find(Int(values[i].nested[0].handle))
                lent[].record.lent_to = holder.copy()
            except:
                pass  # a drop / passthrough word or another library's state: nothing to mark


def member_host_class(record: MemberSchemaRecord) raises -> String:
    """The Python class name of a state made by name, loaded, cloned or handed out (decision (m): mojolearn_estimator_
    class; audit-a3-rust SN5, audit-a3-go SN1): its record's name. A state of mojolearn_member_new is refused in words
    (it has no class). Once per read."""
    if not record.named():
        raise Error("ValueError: mojolearn core C API: the state was made by mojolearn_member_new, not by name: it has no "
            + "class name (make it with mojolearn_estimator_new_named)")
    return record.name.copy()
