# SPDX-License-Identifier: Apache-2.0
# Direct native estimator ABI calls. Python only connects these fixed plans
# at package import; CV never calls a constructor, method or clone callback.
from bindings.native_array_storage_door import native_array_empty
from bindings.native_loaded_module_door import NativeModules, native_loaded_module, _loaded_fields
from bindings.native_class_admission_door import class_record, class_admit
from bindings.msel_plan_records_unpack import MSEL_PLAN_CLASS_SLOT, msel_fields_admitted, msel_fields_admit
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem
from bindings.native_buffer_owner_pack import native_storage_allocate, native_buffer_view
from bindings.native_numpy_metadata_pack import native_numpy_type
from bindings.classical_arrays_door import classical_wrap_array, _store_code
from bindings.msel_inputs_unpack import msel_input
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_pandas_door import classical_admit_value
from bindings.family_common_pack import family_call
from bindings.sequential_admission_door import sequential_admit_value
from bindings.py_model_records import bump_model_generation
from bindings.mode_metadata_native_door import instance_protocol_override, _class_fields
from bindings.mode_answer_door import answer_mode_python
from core.mode_answer import MODE_FAMILY_MSEL
from core.device_route import device_cpu_fast
from bindings.msel_member_device_unpack import msel_member_host_folds
# A built-in schedule parameter's clone by the optimizer owner's typed getstate / setstate (lane LEFT, wave 6).
from bindings.optimizer_schedule_native_door import schedule_run
from bindings.optimizer_admission_door import opt_guards
from bindings.optimizer_public_door import door_ready
from bindings.optimizer_keys_unpack import OPTIMIZER_OPN_SCHEDULE_GETSTATE, OPTIMIZER_OPN_SCHEDULE_SETSTATE


def msel_estimator_plan(model: PythonObject, context: PythonObject) raises -> PythonObject:
    var b = native_loaded_module("builtins")
    var cls = py_type(model)
    if py_type(cls) is not b.type:
        raise Error("TypeError: native cross-validation refuses Python estimator metaclass hooks")
    var plan = py_get(context["family_msel_estimators"], cls)
    if plan is None:
        # Only an exact import-connected built-in can be pending migration.
        # An external class may use any __module__ string (including our
        # namespace); that is neither a native identity nor an ABI promise.
        if py_contains(context["family_msel_pending_estimators"], cls):
            raise Error("RuntimeError: this built-in estimator's native cross-validation schema is pending migration")
        raise Error("TypeError: Python estimator callbacks are not accepted; use a connected native estimator")
    # perf2-msel: the class rows (ancestry and every connected hook identity)
    # are checked once per class state (native_class_admission type watchers;
    # bindings/msel_plan_records.mojo), the instance keys once per dictionary
    # state (dictionary watchers). Without watchers (Python < 3.12) both run on
    # every call as before.
    var mods = NativeModules()
    var class_held = class_record(mods, MSEL_PLAN_CLASS_SLOT, cls)
    if class_held is None or Int(py=class_held) != Int(plan._obj_ptr):
        _msel_check_class_rows(cls, plan, b)
        # The payload is the plan's address (plans live in the import-time
        # registry for the process), never the plan itself: it holds the MRO,
        # and a record must not strongly retain its class.
        class_admit(mods, MSEL_PLAN_CLASS_SLOT, cls, PythonObject(Int(plan._obj_ptr)))
    var fields = py_call(plan["fields_get"], model, cls)
    if msel_fields_admitted(model, fields, plan):
        return plan
    _msel_check_fields(fields, plan, b)
    if py_type(fields) is b.dict:
        msel_fields_admit(model, fields, plan)
    return plan


def _msel_check_class_rows(cls: PythonObject, plan: PythonObject, b: PythonObject) raises:
    var mro = py_call(b.type.__dict__["__mro__"].__get__, cls)
    if len(mro) != len(plan["mro"]):
        raise Error("TypeError: native estimator class ancestry changed")
    for k in range(len(mro)):  # driver-loop: connected estimator class ancestry
        if mro[k] is not plan["mro"][k]:
            raise Error("TypeError: native estimator class ancestry changed")
    var hooks = plan["hooks"]
    # The hook rows are grouped by class (bindings/mojolearn/_native_msel_dispatch.py
    # `register`: every protected name of one ancestor, then the next), so
    # each ancestor's live class mapping is read once per check, not once per
    # name (lane perf-meta-estimators, 2026-11-05: every ensemble member call
    # and every native clone runs this check). The same identities are tested.
    var class_dict = b.type.__dict__["__dict__"].__get__
    # Optional, not a PythonObject(None) sentinel: Mojo 1.2.0 fails to lower a loop-carried PythonObject read and reassigned in the loop (modular/modular#7546).
    var base = Optional[PythonObject]()
    var base_fields = Optional[PythonObject]()
    for k in range(len(hooks)):  # driver-loop: connected estimator method and storage identities
        var hook = hooks[k]
        var owner = hook[0]
        if not base or owner is not base.value():
            base_fields = py_call(class_dict, owner)
            base = owner
        if py_get(base_fields.value(), hook[1]) is not hook[2]:
            raise Error("TypeError: native estimator methods or storage hooks changed")


def _msel_check_fields(fields: PythonObject, plan: PythonObject, b: PythonObject) raises:
    var names = py_call(b.list, fields.keys())
    for k in range(len(names)):  # driver-loop: instance keys before dictionary lookup
        if py_type(names[k]) is not b.str:
            raise Error("TypeError: native estimator state requires exact string keys")
    var protected = plan["protected"]
    for k in range(len(protected)):  # driver-loop: refuse instance method/protocol overrides before dispatch
        # Shared predicate (mode_metadata_native): the trees' native
        # `_has_constructor_parameters` bool is admitted; the class identity
        # is still protected above.
        if instance_protocol_override(fields, protected[k], b):
            raise Error("TypeError: native estimator instance overrides a connected method or protocol")


def msel_estimator_call(model: PythonObject, method: String, args: PythonObject,
                        context: PythonObject, scorer_response: Bool = False) raises -> PythonObject:
    # PythonObject initialization is runtime binding work; default arguments
    # are evaluated at compile time by Mojo.
    return msel_estimator_call(model, method, args, context, scorer_response, PythonObject(None))


def msel_estimator_call(model: PythonObject, method: String, args: PythonObject,
                        context: PythonObject, scorer_response: Bool,
                        keywords: PythonObject) raises -> PythonObject:
    var plan = msel_estimator_plan(model, context)
    if method == "__admit__":
        # Validate constructor configuration without executing any of its
        # Python protocols. Native clone owns the recursive value schemas.
        _ = msel_native_clone(model, context)
        return PythonObject(None)
    return _msel_admitted_dispatch(model, method, args, context, plan, scorer_response, keywords)


def msel_planned_call(model: PythonObject, plan: PythonObject, method: String, args: PythonObject,
                      context: PythonObject, scorer_response: Bool = False) raises -> PythonObject:
    """`msel_estimator_call` for a model whose plan the caller has just
    checked (`msel_estimator_plan`), with
    no Python code run since: the class, hook and instance checks are not
    repeated (lane perf-sweep-msel-nbr-svc: a fold's clone was checked by the
    clone, again by its fit and twice per score)."""
    return _msel_admitted_dispatch(model, method, args, context, plan, scorer_response, PythonObject(None))


def _msel_admitted_dispatch(model: PythonObject, method: String, args: PythonObject,
                            context: PythonObject, plan: PythonObject,
                            scorer_response: Bool, keywords: PythonObject) raises -> PythonObject:
    """`_msel_dispatch_once`, followed through a FITTED SEARCH's response
    (lane w3f3-b, row 3): a member-only search (GridSearchCV,
    RandomizedSearchCV) has no method recipes; its predict, predict_proba,
    decision_function and transform are its best estimator's
    (scikit-learn's `BaseSearchCV` delegations; its own methods are
    `family_msel_delegate`), so a caller that reaches its door (a Voting,
    Stacking, Calibrated or RFE estimator's member call, a scorer's
    response) is answered by `best_estimator_`'s own dispatch. A loop, not
    a recursive call (AGENTS.md part 6: no mutual recursion on the
    bindings' import path); the forward is read only on the miss path."""
    # The loop carries no owned PythonObject from one turn to the next: the step updates `target` and `target_plan`
    # in place through `mut` (Mojo 1.2 lowered the loop-carried form to "operand #1 does not dominate this use" in
    # the PythonObject destructor, w3-integrate-6 host build of the three runtime groups that import this door).
    var target = model
    var target_plan = plan
    var done = False
    for _ in range(8):  # driver-loop: over nested fitted searches (model structure)
        var result = _msel_dispatch_step(target, target_plan, method, args, context, scorer_response, keywords,
                                         done)
        if done:
            return result
    raise Error("RuntimeError: native search delegation is nested more than eight searches deep")


def _msel_dispatch_step(mut target: PythonObject, mut target_plan: PythonObject, method: String,
                        args: PythonObject, context: PythonObject, scorer_response: Bool,
                        keywords: PythonObject, mut done: Bool) raises -> PythonObject:
    """One turn of `_msel_admitted_dispatch`: dispatch on `target`; on a
    fitted search's forward, move `target` and `target_plan` to its best
    estimator, else set `done`."""
    var forward = PythonObject(None)
    var result = _msel_dispatch_once(target, method, args, context, target_plan, scorer_response, keywords,
                                     forward)
    if forward is None:
        done = True
        return result
    target_plan = msel_estimator_plan(forward, context)
    target = forward
    return result


#: Lane w3f3-b: a member-only plan's `fit` and `score`, and (not a search) its
#: class's responses, are served by the model-selection door (it imports the
#: search fit and score, the member fit and the held member's calls; this
#: module cannot without an import cycle). Raised only on a member-only plan's miss path; that door's
#: `family_msel_estimator_call` catches exactly these words. A caller outside
#: it sees them as the refusal they read as.
comptime MSEL_MEMBER_ONLY_OWN_WORDS = "RuntimeError: a member-only estimator's fit or a search's score is served by its model selection door"


def _member_only_own(model: PythonObject, method: String, b: PythonObject) raises -> Bool:
    """A member-only plan's request the model-selection door serves: fit,
    score, and a response its class has (predict, predict_proba,
    decision_function, transform: scikit-learn's attribute). Miss path only."""
    if method == "fit" or method == "score":
        return True
    if not (method == "predict" or method == "predict_proba" or method == "decision_function"
            or method == "transform"):
        return False
    return py_call(b.getattr, py_type(model), PythonObject(method), PythonObject(None)) is not None


def _search_forward(model: PythonObject, method: String, plan: PythonObject, context: PythonObject,
                    b: PythonObject) raises -> PythonObject:
    """The miss path of a MEMBER-ONLY plan: a fitted search's best
    estimator when `method` is one of the search class's own delegated
    response methods (its class has the attribute: scikit-learn's
    `available_if` reads the same), else None. Raises the search's own words
    for a search with no best estimator (`family_msel_delegate`'s)."""
    if not (method == "predict" or method == "predict_proba" or method == "decision_function"
            or method == "transform" or method == "predict_log_proba" or method == "score_samples"
            or method == "inverse_transform"):
        return PythonObject(None)
    var layouts = py_get(context, PythonObject("family_msel_search_layouts"))
    var cls = py_type(model)
    if layouts is None or py_get(layouts, cls) is None:
        return PythonObject(None)
    if py_call(b.getattr, cls, PythonObject(method), PythonObject(None)) is None:
        return PythonObject(None)
    var fields = py_call(plan["fields_get"], model, cls)
    var best = py_get(fields, PythonObject("best_estimator_"))
    if best is None:
        raise Error("AttributeError: This " + String(cls.__name__)
                    + " instance was initialized with refit=False or is not fitted.")
    return best


def _msel_dispatch_once(model: PythonObject, method: String, args: PythonObject,
                        context: PythonObject, plan: PythonObject,
                        scorer_response: Bool, keywords: PythonObject,
                        mut forward: PythonObject) raises -> PythonObject:
    # The caller has checked the exact connected class, its methods and native
    # storage layout through msel_estimator_plan. Admission is a separate
    # operation: reading a clone's constructor parameters must not re-enter
    # the general admission/clone dispatcher. Keep the ordinary method recipes,
    # native-entry checks and keyword/output handling shared with public calls.
    var b = native_loaded_module("builtins")
    var entry = plan["entry"]
    var method_plan = py_get(plan["methods"], PythonObject(method))
    if method_plan is None:
        # A member-only plan (bindings/mojolearn/_native_msel_more.py
        # connect_members: a marked class registered from its mark, without
        # method recipes) reached its own doors: its member could not serve
        # this request, so it is refused in the words the class had before
        # its mark. Read only on this refusal path, never per served call.
        if py_get(plan, PythonObject("member_only")) is not None:
            # lane w3f3-b: a fitted search's response is its best estimator's
            # (`_msel_admitted_dispatch` follows `forward`)
            forward = _search_forward(model, method, plan, context, b)
            if forward is not None:
                return PythonObject(None)
            if _member_only_own(model, method, b):
                # lane w3f3-b: served by the model-selection door that owns
                # the search's own operations, the member fit and the held
                # member's responses (bindings/model_selection_native_door.mojo
                # `_msel_member_only_call`), which catches these words
                raise Error(MSEL_MEMBER_ONLY_OWN_WORDS)
            raise Error("RuntimeError: this built-in estimator's native cross-validation schema is pending migration")
        if entry is None or py_type(entry) is not py_type(b.len):
            raise Error("ImportError: native cross-validation estimator binding is unavailable")
        # Python's (and so scikit-learn's) words for a method the class does not have (a VotingClassifier
        # over NearestNeighbors: `vote.predict` fails with "'NearestNeighbors' object has no attribute 'predict'").
        raise Error("AttributeError: '" + String(py_type(model).__name__) + "' object has no attribute '" + method
                    + "'")
    if entry is None or py_type(entry) is not py_type(b.len):
        raise Error("ImportError: native cross-validation estimator binding is unavailable")
    if keywords is not None:
        # The method's keyword names, read only when keywords were passed
        # (lane ne2-b-members, N068: an empty dict and tuple were built as
        # lookup defaults on every call).
        var table = py_get(plan, "keywords")
        var allowed = PythonObject(None) if table is None else py_get(table, PythonObject(method))
        if allowed is None:
            allowed = Python.tuple()
        # This context is independent of the public prep owner's context.
        # Connect NumPy here before admitting a first-call ndarray keyword;
        # the positional inputs may not have reached a native owner yet.
        classical_connect_numpy(context)
        if py_type(keywords) is not b.dict:
            raise Error("TypeError: native estimator keywords require an exact dict")
        var keys = py_call(b.list, keywords.keys())
        for k in range(len(keys)):  # driver-loop: named fit arguments before native dispatch
            if py_type(keys[k]) is not b.str:
                raise Error("TypeError: native estimator keyword names must be exact strings")
            if not py_contains(allowed, keys[k]):
                raise Error("TypeError: " + String(py_type(model).__name__) + "." + method
                            + " got an unexpected keyword argument '" + String(keys[k]) + "'")
            classical_admit_value(keywords[keys[k]], context)
    if method == "fit" and py_contains(plan, "fit_entry"):
        var fit = plan["fit_entry"]
        if py_type(fit) is not py_type(b.len):
            raise Error("TypeError: native scaler fitting entry is unavailable")
        # call-table: member scaler (plan "fit_entry", a Python-object door) has no native entry yet
        return family_call(fit, model, args[0], args[1], py_get(keywords, "sample_weight")
                           if keywords is not None else PythonObject(None), plan["context"])
    var values = Python.list()
    var recipe = method_plan[1]
    # The model's mode is read once per call, at the first binding item
    # (lane ne2-b-members, N068: the fields and mode were read again for
    # every binding item of the recipe). Same refusals in the same order.
    # Optional, not a PythonObject read and reassigned in a loop (modular/modular#7546 pattern; runtime-fix-save-forest sweep).
    # The mode's presence is the read-once flag.
    var read_mode = Optional[PythonObject]()
    # The member's device, read with its mode (same once-per-call read, same
    # dictionary): a member that says device="cpu" beside a GPU set is handed
    # the CPU identical module of the binding name, connected at import
    # (`family_msel_bindings_cpu`), never the process's GPU module. Only the
    # recipes that name a binding read it (the GP / kernel-ridge and KNN
    # members); every other member's own door routes by its estimator.
    var host = False
    for k in range(len(recipe)):  # driver-loop: fixed native ABI arguments
        var item = recipe[k]
        var kind = String(item[0])
        var value = item[1]
        if kind == "arg":
            value = args[Int(py=item[1])]
        elif kind == "keyword":
            value = py_get(keywords, item[1], item[2]) if keywords is not None else item[2]
        elif kind == "binding":
            if not read_mode:
                var fields = py_call(plan["fields_get"], model, py_type(model))
                var stored = py_get(fields, "numeric_mode")
                if stored is None:
                    stored = context["family_msel_backend_fields"]["_DEFAULT_MODE"]
                if py_type(stored) is not b.str:
                    raise Error("TypeError: native estimator numeric_mode must be an exact string or None")
                # Read once per call (the flag above): the word `fast`, where
                # the identical set answers it (core/mode_answer.mojo, family
                # MSEL), picks the identical row of the binding table.
                answer_mode_python(stored, MODE_FAMILY_MSEL)
                read_mode = stored
                host = msel_member_host_folds(fields, b, context)
                if host and String(stored) != "identical":
                    device_cpu_fast()
            var mode = read_mode.value()
            if host:
                var cpu = py_get(context, "family_msel_bindings_cpu")
                value = PythonObject(None) if cpu is None else py_get(cpu, item[1])
                if value is None:
                    raise Error("ImportError: device='cpu' is not connected for " + String(item[1])
                                + " in this installation")
            else:
                var modes = context["family_msel_bindings"][item[1]]
                value = py_get(modes, mode)
                if value is None:
                    raise Error("ImportError: native estimator binding is unavailable for " + String(mode))
            if py_type(value) is b.str:
                raise Error(String(value))
        _ = py_call(values.append, value)
    var envelope = py_call(b.tuple, values)
    if method == "fit" and plan["forest"] is not None:
        var fields = py_call(plan["fields_get"], model, py_type(model))
        var before = py_get(fields, "_mojolearn_fitting", PythonObject(0))
        if py_type(before) is not b.int:
            raise Error("TypeError: native estimator fit depth must be an exact integer")
        var depth = Int(py=before)
        py_setitem(fields, "_mojolearn_fitting", PythonObject(depth + 1))
        var result = PythonObject(None)
        try:
            # call-table: member forest estimator (family door over the Python model) has no native entry yet
            result = family_call(entry, model, method_plan[0], envelope, plan["context"])
        finally:
            fields = py_call(plan["fields_get"], model, py_type(model))
            if depth > 0:
                py_setitem(fields, "_mojolearn_fitting", PythonObject(depth))
            else:
                _ = py_call(fields.pop, "_mojolearn_fitting", PythonObject(None))
        py_setitem(fields, "_mojolearn_fitted", PythonObject(True))
        return result
    var operation = method_plan[0]
    var override = py_get(py_get(plan, "method_entries", Python.dict()), PythonObject(method))
    if override is not None:
        if py_type(override[0]) is not py_type(b.len):
            raise Error("ImportError: native estimator method binding is unavailable")
        # call-table: member estimator method override (family door over the Python model) has no native entry yet
        return family_call(override[0], model, operation, envelope, override[1])
    if scorer_response and method == "predict":
        var internal_operation = py_get(plan, "scorer_predict_operation")
        if internal_operation is not None:
            operation = internal_operation
    # call-table: member estimator (family door over the Python model) has no native entry yet
    return family_call(entry, model, operation, envelope, plan["context"])


# A NUMPY RANDOMSTATE CONSTRUCTOR PARAMETER (lane w3f2-rng; w3-fix-2 failures row A pcs_randomstate /
# schi2_randomstate: PolynomialCountSketch or SkewedChi2Sampler with random_state=RandomState(0) in a search
# raised the Sequential admission's words). scikit-learn's clone deep-copies it: RandomState.__reduce__ is a
# fresh RandomState over a fresh BitGenerator of the same class, set to RandomState.get_state(legacy=False)
# (the BitGenerator's state plus the legacy gauss cache). Here the same through NumPy's own compiled
# RandomState get_state / set_state, read once from the class dictionaries (exact identities, no attribute
# hook, no user method); the member then draws its seed word natively (pcs_seed). A RandomState subclass or a
# user's own BitGenerator class is refused. The record is read only for a value every native branch declined.
def msel_rng_record(context: PythonObject, connect: Bool = False) raises -> PythonObject:
    """NumPy's RandomState class, its compiled get_state / set_state, the `_bit_generator` getter and the
    five NumPy BitGenerator classes by name, read from the loaded modules' dictionaries once and kept in
    the context (`family_msel_rng`). With `connect` False and numpy.random not loaded, None: no RandomState
    exists, nothing is imported."""
    var record = py_get(context, "family_msel_rng")
    if record is not None:
        return record
    var b = builtin_types()
    var sys = native_loaded_module("sys")
    var random = py_get(sys.modules, "numpy.random")
    if random is None:
        if not connect:
            return PythonObject(None)
        # import-time: one-time cold connection of NumPy's RNG classes in a CV worker; the record is kept in the context
        random = Python.import_module("numpy.random")
    var mtrand = py_get(sys.modules, "numpy.random.mtrand")
    var module_type = py_type(sys)
    if py_type(random) is not module_type or py_type(mtrand) is not module_type:
        raise Error("TypeError: native RandomState cloning requires the native numpy.random modules")
    var randomstate = py_get(_loaded_fields(mtrand), "RandomState")
    if randomstate is None:
        raise Error("TypeError: native RandomState cloning requires NumPy's native RandomState")
    var methods = _class_fields(randomstate)
    var get_state = py_get(methods, "get_state")
    var set_state = py_get(methods, "set_state")
    var state_getter = py_get(methods, "_bit_generator")
    var types = native_loaded_module("types")
    if (get_state is None or set_state is None or py_type(get_state) is types.FunctionType
            or py_type(set_state) is types.FunctionType or py_type(state_getter) is not types.GetSetDescriptorType):
        raise Error("TypeError: native RandomState cloning requires NumPy's compiled RandomState state methods")
    var fields = _loaded_fields(random)
    var names: List[String] = ["MT19937", "PCG64", "PCG64DXSM", "Philox", "SFC64"]
    var classes = Python.dict()
    for i in range(len(names)):  # small-loop(five NumPy BitGenerator classes, once per connection)
        var cls = py_get(fields, PythonObject(names[i]))
        if cls is None:
            raise Error("TypeError: native RandomState cloning requires NumPy's native " + names[i] + " BitGenerator")
        py_setitem(classes, PythonObject(names[i]), cls)
    record = Python.dict()
    py_setitem(record, "randomstate", randomstate)
    py_setitem(record, "get_state", get_state)
    py_setitem(record, "set_state", set_state)
    py_setitem(record, "state_get", state_getter.__get__)
    py_setitem(record, "bitgenerators", classes)
    py_setitem(record, "classes", py_call(b[].t_tuple, py_call(classes.values)))
    py_setitem(context, "family_msel_rng", record)
    return record


def msel_randomstate_state(value: PythonObject, record: PythonObject) raises -> PythonObject:
    """RandomState.get_state(legacy=False) of an exact RandomState whose BitGenerator is one of NumPy's
    own classes (checked first, so no user `state` property runs)."""
    var bitgen = py_call(record["state_get"], value, record["randomstate"])
    var classes = record["classes"]
    var found = False
    for i in range(len(classes)):  # small-loop(five NumPy BitGenerator classes)
        found = found or py_type(bitgen) is classes[i]
    if not found:
        raise Error("TypeError: native cloning of a numpy RandomState supports NumPy's MT19937, PCG64, PCG64DXSM, Philox and SFC64 bit generators; a user's own BitGenerator class is not supported")
    var state = py_call(record["get_state"], value, PythonObject(False))
    return state


def msel_randomstate_from_state(state: PythonObject, record: PythonObject) raises -> PythonObject:
    """A fresh exact RandomState over a fresh BitGenerator of the class `state` names, set to `state`
    (the RandomState.get_state(legacy=False) record): what deepcopy of a RandomState returns."""
    var b = builtin_types()
    if py_type(state) is not b[].t_dict:
        raise Error("TypeError: native RandomState state must be an exact dict")
    var name = py_get(state, "bit_generator")
    if name is None or py_type(name) is not b[].t_str:
        raise Error("TypeError: native RandomState state must name its bit generator")
    var cls = py_get(record["bitgenerators"], name)
    if cls is None:
        raise Error("TypeError: native cloning of a numpy RandomState supports NumPy's MT19937, PCG64, PCG64DXSM, Philox and SFC64 bit generators; a user's own BitGenerator class is not supported")
    # A fixed seed: set_state overwrites the whole state at once (a None seed would read OS entropy through
    # Python's secrets module). The fresh SeedSequence is used only by spawn, which no estimator calls.
    var bitgen = py_call(cls, PythonObject(0))
    var fresh = py_call(record["randomstate"], bitgen)
    _ = py_call(record["set_state"], fresh, state)
    return fresh


def msel_clone_parameter(value: PythonObject, context: PythonObject, depth: Int = 0) raises -> PythonObject:
    if depth > 64:
        raise Error("TypeError: native estimator configuration exceeds the supported nesting depth")
    var b = native_loaded_module("builtins")
    var kind = py_type(value)
    if value is None or kind is b.bool or kind is b.int or kind is b.float or kind is b.complex or kind is b.str or kind is b.bytes or kind is b.range:
        return value
    if kind is b.type and py_contains(context["family_msel_splitter_layouts"], value):
        # Repeated splitters store their exact native splitter class as data.
        return value
    if kind is b.dict:
        var result = Python.dict()
        var pairs = py_call(b.list, value.items())
        for k in range(len(pairs)):  # driver-loop: native constructor parameter mapping
            var key = msel_clone_parameter(pairs[k][0], context, depth + 1)
            py_setitem(result, key, msel_clone_parameter(pairs[k][1], context, depth + 1))
        return result
    if kind is b.list or kind is b.tuple or kind is b.set or kind is b.frozenset:
        var items = py_call(b.list, value)
        var result = Python.list()
        for k in range(len(items)):  # driver-loop: native constructor parameter containers
            _ = py_call(result.append, msel_clone_parameter(items[k], context, depth + 1))
        return result if kind is b.list else py_call(kind, result)
    classical_connect_numpy(context)
    var scalars = context["scalar_types"]
    for k in range(len(scalars)):  # driver-loop: connected immutable NumPy scalar classes
        if kind is scalars[k]:
            return value
    if kind is context["array_class"]:
        sequential_admit_value(value, context)
        var packed = msel_input(value, "constructor parameter", context)
        var store = native_array_empty(String(_store_code(String(packed.dtype))))
        _ = py_call(store.frombytes, py_call(packed._mv.tobytes))
        _ = packed  # keep the native buffer owner alive through the copy
        return classical_wrap_array(store, packed.shape, String(packed.dtype), "C", context)
    if kind is py_get(context, "ndarray"):
        sequential_admit_value(value, context)
        # Numeric primitive dtype bytes own no Python object references.
        # Copy the admitted native buffer, then wrap independent storage;
        # neither ndarray.copy nor deepcopy/NumPy Python hooks are called.
        if Bool(py=value.dtype.hasobject):
            raise Error("TypeError: native constructor buffers cannot contain Python object references")
        var view = native_buffer_view(value)
        var order = PythonObject("F" if Bool(py=view.f_contiguous) and not Bool(py=view.c_contiguous) else "C")
        var store = py_call(b.bytearray, py_call(view.tobytes, order))
        var cls = native_numpy_type("ndarray", context)
        return py_call(cls, view.shape, dtype=value.dtype, buffer=store, order=order)
    if kind is context["array_type"]:
        var result = native_array_empty(String(value.typecode))
        var view = native_buffer_view(value)
        _ = py_call(result.frombytes, py_call(view.tobytes))
        _ = view  # keep the acquired native buffer alive through the copy
        return result
    if kind is b.bytearray:
        return py_call(b.bytearray, value)
    if py_type(kind) is b.type and py_contains(context["family_msel_estimators"], kind):
        return msel_native_clone(value, context, depth + 1)
    if kind is py_get(context, "family_msel_scorer_class"):
        # A native scorer (get_scorer / make_scorer) held as a parameter: a
        # search's `scoring`, cloned when the search itself is a member
        # (bindings/msel_member_units_door.mojo `msel_member_refit` clones
        # the search; lane mf-gate-fix-d: before this branch it reached the
        # Sequential admission's TypeError). scikit-learn's clone deep-copies
        # a non-estimator parameter: a fresh scorer of the exact class whose
        # fields are clones of the given's; its metric function is an
        # import-time native plan, kept by identity and never invoked here.
        # The ancestry check is the scorer release's (msel_search_state_door).
        var ancestry = py_call(b.type.__dict__["__mro__"].__get__, kind)
        if len(ancestry) != 2 or ancestry[1] is not b.object:
            raise Error("TypeError: native scorer cloning refuses inherited lifecycle hooks")
        # A scorer of the scorer table (get_scorer(name)) is a shared, never
        # written import-time record: kept by identity, which is how the
        # search kind reads its name back (providers/python/
        # member_ensemble_boundary_door.mojo `_scorer_name`).
        var table = py_call(b.list, py_call(context["family_msel_scorers"].values))
        for k in range(len(table)):  # driver-loop: over the scorer table (a fixed table, once per scorer parameter)
            if table[k] is value:
                return value
        var source = py_call(context["family_msel_scorer_fields"], value, kind)
        if py_type(source) is not b.dict:
            raise Error("TypeError: native scorer fields must be an exact dict")
        var scorer = native_storage_allocate(kind)
        var fields = py_call(context["family_msel_scorer_fields"], scorer, kind)
        var pairs = py_call(b.list, source.items())
        for k in range(len(pairs)):  # driver-loop: over the scorer's fields (five, fixed)
            var key = pairs[k][0]
            if py_type(key) is not b.str:
                raise Error("TypeError: native scorer fields require exact string keys")
            if String(py=key) == "_score_func":
                py_setitem(fields, key, pairs[k][1])
            else:
                py_setitem(fields, key, msel_clone_parameter(pairs[k][1], context, depth + 1))
        return scorer
    # A FUNCTION parameter (a callback, a refit policy, a schedule; lane
    # w3-fix-b row 14): scikit-learn's clone keeps it by identity
    # (`copy.deepcopy` treats functions and builtins as atomic), so the clone
    # carries the reference and never calls it; the estimator's or the
    # search's own door then refuses it in its words. Read only for a value
    # every branch above declined (no cost on the native parameters).
    var types = native_loaded_module("types")
    if kind is types.FunctionType or kind is types.BuiltinFunctionType:
        return value
    # A BUILT-IN LEARNING-RATE SCHEDULE (StepLR, ExponentialLR, OneCycleLR, ConstantLR, WarmupLinearLR,
    # WarmupCosineLR; lane w3f2-rfe, failures row A: a recurrent estimator's `lr_schedule` in a search raised
    # the Sequential admission's words below). scikit-learn's clone deep-copies it: a fresh instance of the
    # exact class with the same settings. Here: the optimizer owner's own compiled getstate and setstate
    # (the pickle and copy pair, bindings/optimizer_schedule_native_door.mojo), which copy the stored
    # settings and bind the fresh instance's native rate block; no Python method runs. The entry and its
    # context are connected at import (bindings/mojolearn/_families.py). Read only for a value every branch
    # above declined.
    var schedules = py_get(context, "family_msel_schedule_context")
    if schedules is not None:
        var classes = schedules["schedules"]
        for k in range(len(classes)):  # driver-loop: over the connected built-in schedule classes (six)
            if kind is classes[k]:
                # TYPED CALLS (lane LEFT, wave 6): the optimizer owner's getstate and setstate are the typed body
                # `schedule_run` (bindings/optimizer_schedule_native_door.mojo), called as the sequence family's
                # door calls it (bindings/sequence_optimizer_native_door.mojo:690), each after the two guards the
                # optimizer router ran for the same names on this context (bindings/optimizer_native_router_door.mojo
                # `optimizer_native`: `opt_guards` :626, `door_ready` :631, then `schedule_run` :666): the same
                # refusals in the same order. Before, both went by NAME through the optimizer image's compiled
                # export (`family_msel_schedule_entry`, `py_call(entry, "schedule_getstate", value, (), None, ...)`)
                # with boxed values; that entry, and its "not compiled" refusal, are no longer needed.
                opt_guards(schedules)
                door_ready(schedules)
                var state = schedule_run(OPTIMIZER_OPN_SCHEDULE_GETSTATE, value, Python.tuple(), schedules)
                var fresh = native_storage_allocate(kind)
                opt_guards(schedules)
                door_ready(schedules)
                _ = schedule_run(OPTIMIZER_OPN_SCHEDULE_SETSTATE, fresh, Python.tuple(state), schedules)
                return fresh
    # A numpy RandomState (msel_rng_record above): a fresh RandomState of the same state, as scikit-learn's
    # clone gives. Read only for a value every branch above declined.
    var rng = msel_rng_record(context)
    if rng is not None and kind is rng["randomstate"]:
        var state = msel_randomstate_state(value, rng)
        var fresh_rng = msel_randomstate_from_state(state, rng)
        return fresh_rng
    # Never invoke deepcopy/__reduce__/buffer protocols of an arbitrary
    # object. Additional native buffer/schema migration remains explicit
    # debt rather than sharing mutable constructor or fitted state.
    sequential_admit_value(value, context)
    raise Error("RuntimeError: native cloning of this constructor parameter remains pending migration")


def _msel_user_splitter(name: PythonObject, value: PythonObject, context: PythonObject) raises -> Bool:
    """A constructor parameter named `cv` that is a user's own splitter
    object: not None, no builtin scalar or container, not one of OUR
    splitters (`family_msel_splitter_layouts`), its class a plain `type`
    (no metaclass hook). Exact type identities only; nothing is called."""
    var b = native_loaded_module("builtins")
    if py_type(name) is not b.str or String(py=name) != "cv" or value is None:
        return False
    var kind = py_type(value)
    if py_type(kind) is not b.type:
        return False
    if (kind is b.int or kind is b.bool or kind is b.float or kind is b.str or kind is b.list or kind is b.tuple
            or kind is b.dict or kind is b.set or kind is b.frozenset):
        return False
    return not py_contains(context["family_msel_splitter_layouts"], kind)


def msel_native_clone(model: PythonObject, context: PythonObject, depth: Int = 0) raises -> PythonObject:
    if depth > 64:
        raise Error("TypeError: native estimator configuration exceeds the supported nesting depth")
    var b = native_loaded_module("builtins")
    var plan = msel_estimator_plan(model, context)
    var names = plan["parameters"]
    var given: PythonObject
    if plan["forest"] is not None:
        # call-table: member forest get_params (trees door over the Python model) has no native entry yet
        given = family_call(plan["entry"], model, "trees_forest_get_params", Python.tuple(), plan["context"])
    elif plan["init"] is None or not py_contains(plan["methods"], "get_params"):
        # A native initializer without a get_params recipe (KernelDensity,
        # ARIMA, Cholesky): its constructor stores each parameter under its
        # own name, so the stored fields are the parameters.
        given = py_call(plan["fields_get"], model, py_type(model))
    else:
        given = _msel_admitted_dispatch(model, "get_params", Python.tuple(), context,
                                        plan, False, PythonObject(None))
    var parameters = Python.dict()
    var args = Python.list()
    for k in range(len(names)):  # driver-loop: fixed constructor parameters, no fitted state
        if not py_contains(given, names[k]):
            raise Error("TypeError: native constructor parameter is missing from estimator state")
        var value = PythonObject(None)
        try:
            value = msel_clone_parameter(given[names[k]], context, depth + 1)
        except error:
            # A USER'S SPLITTER OBJECT as a meta-estimator's `cv` (lane w3f5-b; a Stacking / Calibrated base in a
            # search: the search's and its candidates' clones raised the Sequential admission's words before the
            # base's own refusal). scikit-learn's clone deep-copies it; here the clone carries the reference, as a
            # function parameter is carried: it is never called, and the clone's own door refuses it in its words
            # ("Python callbacks cannot execute") before anything is fitted. Read only on the refusal path.
            if not _msel_user_splitter(names[k], given[names[k]], context):
                raise error^
            value = given[names[k]]
        py_setitem(parameters, names[k], value)
        _ = py_call(args.append, value)
    var result = native_storage_allocate(py_type(model))
    if plan["forest"] is not None:
        var fields = py_call(plan["fields_get"], result, py_type(result))
        _ = py_call(fields.update, parameters)
        py_setitem(fields, "_has_constructor_parameters", PythonObject(True))
        # Public forest constructors store parameters verbatim; native fit
        # derives/validates configuration in its original owner later.
    elif plan["init"] is None:
        # Exact fixed constructor schemas containing only field assignments.
        var fields = py_call(plan["fields_get"], result, py_type(result))
        _ = py_call(fields.update, parameters)
        var fixed = py_get(plan, "initial_fields")
        if fixed is not None:
            _ = py_call(fields.update, msel_clone_parameter(fixed, context))
    else:
        var entry = plan["entry"]
        if entry is None or py_type(entry) is not py_type(b.len):
            raise Error("ImportError: native estimator constructor binding is unavailable")
        # call-table: member estimator constructor (family door over the Python model) has no native entry yet
        _ = family_call(entry, result, plan["init"], py_call(b.tuple, args), plan["context"])
    return result


def msel_native_set_params(model: PythonObject, params: PythonObject,
                           context: PythonObject) raises -> PythonObject:
    """`set_params(**params)`. LANE w3f5-b: a nested key `<name>__<sub>` of a
    plan without a set_params recipe (the exact-constructor and native-
    initializer plans: MultiOutputClassifier, the member-only metas) sets
    `<sub>` on the estimator stored under `<name>`, after the direct keys, as
    scikit-learn's BaseEstimator.set_params orders them (was: "invalid native
    estimator parameter estimator__n_neighbors" for a search's candidate).
    One work list over the nested estimators (model structure), no recursion."""
    var b = native_loaded_module("builtins")
    # The work list exists only once a nested key is met (None: no allocation
    # on the common call, a candidate's own keys).
    var targets = PythonObject(None)
    var groups = PythonObject(None)
    _msel_set_params_one(model, params, context, targets, groups)
    var i = 0
    while targets is not None and i < len(targets):  # driver-loop: over the nested estimators named (model structure)
        var target = _msel_nested_estimator(targets[i][0], targets[i][1], context, b)
        _msel_set_params_one(target, groups[i], context, targets, groups)
        i += 1
    return model


def _msel_nested_estimator(owner: PythonObject, name: PythonObject, context: PythonObject,
                           b: PythonObject) raises -> PythonObject:
    """The estimator `owner` stores under the parameter `name` (after its
    direct keys were set), the target of its `<name>__<sub>` keys; a value
    that is no connected Mojolearn estimator is refused in the setter's words."""
    var plan = msel_estimator_plan(owner, context)
    var fields = py_call(plan["fields_get"], owner, py_type(owner))
    var held = py_get(fields, name)
    if held is None or py_type(py_type(held)) is not b.type or not py_contains(context["family_msel_estimators"],
                                                                              py_type(held)):
        raise Error("ValueError: invalid native estimator parameter " + String(py=name) + "__")
    return held


def _msel_set_params_one(model: PythonObject, params_in: PythonObject, context: PythonObject,
                         mut targets: PythonObject, mut groups: PythonObject) raises:
    """One estimator's keys of `msel_native_set_params`: its direct keys set
    here; its nested keys, grouped by the parameter they name, appended to
    the work list (`targets` gets (model, name), `groups` the sub-keys;
    made on the first nested key)."""
    # Generation word (bindings/py_model_records.mojo, lane ne1-e-records):
    # every stamped record of this object misses from here on.
    _ = bump_model_generation(model)
    var b = native_loaded_module("builtins")
    var plan = msel_estimator_plan(model, context)
    var params = params_in
    if py_type(params) is not b.dict:
        raise Error("TypeError: native estimator parameters require a native dict")
    var keys = py_call(b.list, params.keys())
    for k in range(len(keys)):  # driver-loop: parameter admission before hashing or native setter dispatch
        if py_type(keys[k]) is not b.str:
            raise Error("TypeError: native estimator parameter names must be exact strings")
        sequential_admit_value(params[keys[k]], context)
    if len(keys) == 0:
        return
    var sep = PythonObject("__")
    var any_nested = False
    for k in range(len(keys)):  # driver-loop: over the given keys (str.__contains__, no allocation)
        any_nested = any_nested or py_contains(keys[k], sep)
    if any_nested and plan["forest"] is None and not py_contains(plan["methods"], PythonObject("set_params")):
        # LANE w3f5-b: the nested keys, by the parameter they name (a plan with
        # a set_params recipe, and a forest, take them in their own setter).
        var direct = Python.dict()
        var nested = Python.dict()
        for k in range(len(keys)):  # driver-loop: over the given keys (nested ones grouped by their estimator)
            var parts = py_call(keys[k].partition, sep)
            if String(py=parts[1]).byte_length() == 0:
                py_setitem(direct, keys[k], params[keys[k]])
                continue
            var head = parts[0]
            if not py_contains(plan["parameters"], head):
                raise Error("ValueError: invalid native estimator parameter " + String(py=keys[k]))
            var group = py_get(nested, head)
            if group is None:
                group = Python.dict()
                py_setitem(nested, head, group)
            py_setitem(group, parts[2], params[keys[k]])
        if len(nested) > 0:
            if targets is None:
                targets = Python.list()
                groups = Python.list()
            var heads = py_call(b.list, nested.keys())
            for h in range(len(heads)):  # driver-loop: over the nested estimators named (model structure)
                _ = py_call(targets.append, Python.tuple(model, heads[h]))
                _ = py_call(groups.append, nested[heads[h]])
            params = direct
            keys = py_call(b.list, params.keys())
            if len(keys) == 0:
                return
    if plan["init"] is None and plan["forest"] is None and not py_contains(plan["methods"], PythonObject("set_params")):
        # These exact constructors only assign their stored parameter schema.
        # Native search can reset them without a Python ParamsMixin call.
        var fields = py_call(plan["fields_get"], model, py_type(model))
        var names = plan["parameters"]
        var given = Python.dict()
        for k in range(len(names)):  # driver-loop: retain constructor configuration only
            py_setitem(given, names[k], fields[names[k]])
        for k in range(len(keys)):  # driver-loop: validate all names before mutating state
            if not py_contains(names, keys[k]):
                raise Error("ValueError: invalid native estimator parameter " + String(keys[k]))
            py_setitem(given, keys[k], msel_clone_parameter(params[keys[k]], context))
        _ = py_call(fields.clear)
        _ = py_call(fields.update, given)
        var fixed = py_get(plan, "initial_fields")
        if fixed is not None:
            _ = py_call(fields.update, msel_clone_parameter(fixed, context))
        return
    if plan["forest"] is None and not py_contains(plan["methods"], PythonObject("set_params")):
        # A NATIVE INITIALIZER without a set_params recipe (KernelDensity,
        # ARIMA, Cholesky; a member-only plan with a native constructor, the
        # Gbdt kinds of bindings/mojolearn/_native_msel_more.py
        # `_TEXT_MODEL_MEMBERS`): its constructor stores each parameter under
        # its own name (`msel_native_clone` reads them so), so the stored
        # parameters with `params` set are handed to that constructor again,
        # as a clone is built: its own checks and derived fields, no Python
        # method. Lane w3f2-cv (gate 14f1 digests mf_clu6 kde_*: "native
        # estimator has no set_params"; a member-only plan: "schema is
        # pending migration", msel_estimator_call). Once per candidate.
        var entry = plan["entry"]
        if entry is None or py_type(entry) is not py_type(b.len):
            raise Error("ImportError: native estimator constructor binding is unavailable")
        var fields = py_call(plan["fields_get"], model, py_type(model))
        var names = plan["parameters"]
        for k in range(len(keys)):  # driver-loop: validate all names before mutating state
            if not py_contains(names, keys[k]):
                raise Error("ValueError: invalid native estimator parameter " + String(keys[k]))
        var args = Python.list()
        for k in range(len(names)):  # driver-loop: fixed constructor parameters, in the constructor's order
            if py_contains(params, names[k]):
                _ = py_call(args.append, msel_clone_parameter(params[names[k]], context))
            elif py_contains(fields, names[k]):
                _ = py_call(args.append, fields[names[k]])
            else:
                raise Error("TypeError: native constructor parameter is missing from estimator state")
        _ = py_call(fields.clear)
        # call-table: member estimator constructor (family door over the Python model) has no native entry yet
        _ = family_call(entry, model, plan["init"], py_call(b.tuple, args), plan["context"])
        return
    if plan["forest"] is None:
        _ = msel_estimator_call(model, "set_params", Python.tuple(params), context)
        return
    # call-table: member forest get_params (trees door over the Python model) has no native entry yet
    var values = family_call(plan["entry"], model, "trees_forest_get_params", Python.tuple(), plan["context"])
    var unknown = Python.list()
    for k in range(len(keys)):  # driver-loop: complete forest parameter name validation before mutation
        if not py_contains(values, keys[k]):
            _ = py_call(unknown.append, keys[k])
    if len(unknown):
        raise Error("Invalid parameter(s) " + String(py_call(b.repr, py_call(b.sorted, unknown)))
                    + " for " + String(py_type(model).__name__))
    _ = py_call(values.update, params)
    var fields = py_call(plan["fields_get"], model, py_type(model))
    _ = py_call(fields.clear)
    _ = py_call(fields.update, values)
    py_setitem(fields, "_has_constructor_parameters", PythonObject(True))
