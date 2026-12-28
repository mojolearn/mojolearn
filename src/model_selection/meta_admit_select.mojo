# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META ADMISSION OF RFE AND ITERATIVEIMPUTER WITHOUT PYTHON (lane p3-e1d META-SELECT, pass 3, 2026-12-06;
docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row E1d, 3.5). The contract of core/meta_admit_named.mojo:

    meta_admit_select_serves(e) -> Bool      RFE (schema kind 14) and IterativeImputer (16), family ENSEMBLE
    meta_admit_select(e, keys, values, nested) -> MemberPlan
                                             the admitted plan from the checked named values and the nested estimator
                                             handle; every clone it used appended to `nested` (the C owner keeps its
                                             fit-stage checks: core/member_host_door.mojo `member_host_nested_fit`)

RFE (THE RFE KIND, core/ensemble_member.mojo kinds 14 / 15): what bindings/member_ensemble_boundary_door.mojo:6889
`_admit_rfe` reads from Python objects, from the schema finals and the nested handle, with the REFUSALS OF RFE'S OWN
DOOR (the C path has no "caller takes its own path": every case the Python kind admission answers False for is the
door's, and the door raises these words):
  * a LEAF estimator: bindings/member_rfe_boundary_door.mojo:186 `_rfe_base_admit` (raising: `rfe_base_admit_door`):
    Cholesky's own words, the tree / forest importance word (NEW word 10) for 'auto' / 'feature_importances_', the
    kind-exact mask asked once with it, the class / kind classifier agreement, fit and export, the importance block
    (core/prep_select_run.mojo `rfe_member_source_named`) and the three attributes PACK publishes only under a setting;
  * a META estimator (a search, an RFE, a stack, ...) or a DOTTED importance_getter: bindings/prep_select_native_door.
    mojo:116 `_rfe_meta_base` and bindings/member_rfe_boundary_door.mojo:328 `rfe_dotted_path`, as many steps as it names
    (`_dotted`: best_estimator_ / estimator_ / final_estimator_ / named_steps.<name>, each read from the named values of
    the nested META the step before it is); the leaf's importance word through core/ensemble_member.mojo
    `meta_plan_leaf_importances`, as the Python admission sets it;
  * n_features_to_select and step as typed words (`rfe_count_words` :422, int() in Python's words), the block, squared,
    importance word, the x_prep image's work switch and scope bit (`rfe_image` :466 over this library's x_prep transport,
    core/member_route_rows_meta.mojo `meta_route_entries().prep`), then `meta_admit_plan` and `meta_plan_rfe`.
ITERATIVEIMPUTER (THE ITERATIVEIMPUTER KIND, held for the C path by core/meta_iterimp_owner.mojo): the owner's NEW
words (II_OWNER_*) from the finals as bindings/prep_iterimp_native_door.mojo `_initial_request` / `_fit_request` read
them, the initial imputer's route words from this library's Prep route (core/member_route_rows_fam2f.mojo
`fam2f_route_words` of SimpleImputer: the radix median, the blocked statistics, the R3 work region), the output
region from the Prep route's PREP_ROUTE_OUT, and the supplied estimator's clone (family, kind, schema index, mask, NEW
words). The plan's member entry is the owner's; its route is the Prep route of this library (the x_prep transport the
kind's runner reads: `route.second`, `route.flags`), the device-work address with it.

WHEN: the admission runs at construction (W1's capi `_meta_new_named`), where Python reads these values at fit. Values
a fit stage refuses (core/schema/ensemble_select.json) are read leniently here and refused at the fit in Python's
words. AUDIT-P3-E1D (the stage timing): nothing Python raises at fit raises here. A value that is not an estimator is
refused by the schema's fit stage (a placeholder plan whose FIT refuses first); int() of n_features_to_select / step
and the estimator's admission (leaf, META, the dotted path) are KEPT in the plan entry and raised by the RFE kind's
FIT where the door raises them (core/ensemble_member.mojo `meta_plan_rfe_door`, `_rfe_check`: after X, before
n_features_to_select / after step's check), with the sample_weight words of an estimator that reads none. Raised
here: only the C ABI's own words (a stale, foreign or raw-words handle, `meta_nested_of_handle`) and the C_PENDING
refusals (a nested class_weight dict; IterativeImputer has none left: lane w35-core serves a meta-estimator of another
library and a search or a carrier of a search at `_admit_iterimp`).

SECOND BINARY: compiled into the C library only (core/meta_admit.mojo reads the C state table); no state of its own.
Cost: once per META construction: one clone, one capability call (a leaf RFE estimator), a handful of compares and
word appends; nothing per call, fit or row. Serial by nature (one estimator, its words).
"""
from std.math import isnan, isinf, inf, nan
from std.memory import bitcast
from core.entry_table import EntryRef
from core.py_str_repr import py_str_repr
from core.member_abi import (
    MemberPlan, MemberRef, member_kind_capabilities, MEMBER_CAN_FIT, MEMBER_CAN_EXPORT, MEMBER_CAN_CLASSIFIER,
    MEMBER_CAN_IMPORTANCES, MEMBER_CAN_SAMPLE_WEIGHT,
)
from core.member_families import (
    MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_TREE, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_XCLUSTER,
    MEMBER_FAMILY_DISCRIMINANT, MEMBER_FAMILY_XDECOMP, MEMBER_FAMILY_PREP,
)
# lane layer-ens (2026-12-10): the Prep route's words through the floor's resolver (`member_route_words`, the same
# fam2f_route_words in one build, the prepsel unit's answer in a split build), not the prepsel unit's rows file
from core.member_route_resolve import member_route, member_route_words
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, member_route_device_refusal
from core.member_schema import schema_words_staged_on  # lane w73a-devices: the construction's own device word
from core.member_schema import schema_repr  # lane w550-a2: the selectors' refusals' {repr}
from model_selection.msel_route_entries import meta_route_entries  # lane untangle2-meta: not the Ensemble rows
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SchemaNested, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL,
    SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_ESTIMATOR,
    SCHEMA_VALUE_DICT,
)
from ensemble.meta_admit import (
    MetaNested, meta_nested_of_handle, meta_nested_release, meta_admit_plan, meta_admit_handle, meta_admit_release,
)
from core.member_plan_own import member_plan_own_words  # lane nested-meta P3 a4: the owner's copy of its estimator
from core.env_switches import xprep_r3  # audit layer-ens: moved from x_prep/x_prep_native_owner_run.mojo
from core.prep_kinds import PREP_KIND_IMPUTER  # lane layer-ens: the kind word's home, not the Prep member
from x_prep.prep_route_words import PREP_ROUTE_OUT  # lane layer-ens: the words leaf, not the prep record's run
from core.prep_kinds import IMP_MEAN, IMP_MEDIAN, IMP_MOST_FREQUENT, IMP_CONSTANT  # audit layer-ens: moved there
# lane seams (2026-12-10): RFE's source rule and words moved unchanged to core (rule b: was x_prep/prep_select_run.mojo)
from core.rfe_source import (
    rfe_member_source_named, RfeSource, rfe_block_of, RFE_COMPUTED_BAYES_SIGMA, RFE_SELECT_HALF, RFE_SELECT_FRACTION,
    RFE_SELECT_COUNT, RFE_NO_IMPORTANCES,
)
from ensemble.ensemble_member import (
    META_RFE_CLASSIFIER, META_RFE_REGRESSOR, META_ITERIMP, META_SEARCH_CLASSIFIER, META_SEARCH_REGRESSOR,
    META_STACK_CLASSIFIER, META_STACK_REGRESSOR, META_BLOCK_FORWARD, META_LEAF_IMPORTANCE_WORD, meta_plan_rfe,
    meta_plan_leaf_importances, meta_plan_refuse, META_RFE_WORDS,
    # SHARED NEED 7 of audit-p3-e1d (core/ensemble_member.mojo, E0's file): applied with this lane's merge
    meta_plan_rfe_door, META_RFE_DOOR_COUNTS, META_RFE_DOOR_STEP, META_RFE_DOOR_MASK,
)
# lane seams (2026-12-10): the IterativeImputer owner's NEW words from core and its entry through the prep stack's seam
# (x_prep/seam_iterimp_owner.mojo: the entry itself in the single library), not the owner's module (rule b)
from x_prep.seam_iterimp_owner import seam_meta_iterimp_owner
from core.meta_words import META_PARAM_COUNT  # lane w33-iterimp: THE NESTED META's six plan words
from core.meta_words import meta_carrier_renews  # lane w35-core: THE NESTED SEARCH's carrier test
from ensemble.ensemble_member import meta_plan_release  # lane w35-core: THE IMPUTER'S OWN ENTRY on a refusal
# lane w550-a2: SelectFromModel, RFECV and SequentialFeatureSelector on the RFE kind (their tail words, the rule words)
from ensemble.ensemble_member import META_SFS_AUTO, META_SFS_COUNT, META_SFS_FRACTION
from x_prep.rfe_fit_words import RFE_MODE_RFE, RFE_MODE_FROM_MODEL, RFE_MODE_CV, RFE_MODE_SEQUENTIAL
from core.select_model_rule import SELECT_THRESHOLD_NUMBER, SELECT_THRESHOLD_MEAN, SELECT_THRESHOLD_MEDIAN
from core.select_model_rule import SELECT_THRESHOLD_FITTED_L1  # lane w550-a2a: ElasticNetCV's fitted l1_ratio_
# lane w983: the steps of a dotted importance_getter (`_hop`, `_pipe_hop`, `_dotted`)
from core.meta_words import (
    META_PIPE_CLASSIFIER, META_PIPE_REGRESSOR, META_SELF_TRAINING, META_FIXED_THRESHOLD, META_TUNED_THRESHOLD,
    META_PARAM_SERVING, META_PARAM_RENEW_NESTED,  # (and an RFE over a search, nested: `_admit_rfe_with`)
)
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_HANDLE_DROP, SCHEMA_HANDLE_PASSTHROUGH
from core.member_state_table import member_state_find_held
from core.meta_words import META_FROZEN, META_RFE_RENEW_SEARCH, META_RFE_RENEW_CARRIER, META_RFE_PREFIT_FIT  # lane w931a
from core.member_schema_text import schema_parse_float
# lane w550-a2a: RFECV's construction carrier (lane w696: the search kind's construction admission,
# `_construction_carrier`; lane w696a: from its leaf, model_selection/meta_admit_search_make.mojo, never from
# meta_admit_search.mojo, which imports this module for an RFE candidate: that was a module cycle)
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from model_selection.meta_admit_search_make import meta_admit_search
from core.meta_iterimp_words import (
    II_OWNER_CAPABILITIES, II_OWNER_KIND, II_OWNER_STORE, II_OWNER_FAMILY, II_OWNER_NESTED_KIND,
    II_OWNER_INDEX, II_OWNER_MASK, II_OWNER_MARK, II_OWNER_MISSING, II_OWNER_POSTERIOR, II_OWNER_MAX_ITER,
    II_OWNER_TOL, II_OWNER_NNF, II_OWNER_STRATEGY, II_OWNER_FILL, II_OWNER_ORDER, II_OWNER_SKIP, II_OWNER_SEED_LO,
    II_OWNER_SEED_HI, II_OWNER_INDICATOR, II_OWNER_KEEP_EMPTY, II_OWNER_QSELECT, II_OWNER_STATS, II_OWNER_WORK,
    II_OWNER_REGION, II_OWNER_HEAD, II_OWNER_RENEW,
)

# (Deleted, lane w35-core 2026-12-12: ITERIMP_NESTED_FOREIGN, the refusal of a meta-estimator another Mojolearn library
# made as IterativeImputer's estimator; served: `_admit_iterimp` THE NESTED META OF THE OTHER LIBRARY.)


def meta_admit_select_serves(e: SchemaEstimator) -> Bool:
    """Whether `meta_admit_select` admits schema estimator `e`: RFE and IterativeImputer (family ENSEMBLE)."""
    return e.family == MEMBER_FAMILY_ENSEMBLE and (
        e.kind == META_RFE_CLASSIFIER or e.kind == META_RFE_REGRESSOR or e.kind == META_ITERIMP)


def meta_admit_select(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                      mut nested: List[MetaNested]) raises -> MemberPlan:
    """The admitted plan of RFE or IterativeImputer (module note). Once per META construction. (Lane
    w42-compile-fix: the renew entry's code address argument is gone; an IterativeImputer over a search keeps the flag
    core/meta_iterimp_words.mojo II_OWNER_RENEW and its prep stack reaches the entry through II_RENEW_LATE_KEY.)"""
    # THE ESTIMATOR'S OWN DEVICE (lane w73a-devices, the sibling of ensemble/meta_admit_boost.mojo's lane
    # w73-parity-b-device fix): this library's column, a device of another column refused as
    # ensemble/meta_admit_vote.mojo and meta_admit_boost refuse it, before anything is cloned or admitted. Was not asked
    # here (`meta_admit_plan` and the imputer's Prep route take the default device): on a GPU library RFE(device='cpu')
    # and IterativeImputer(device='cpu') were made and fitted on the GPU, so the C root never forwarded them to the CPU
    # column (it forwards a construction, a set_params remake and a load on MEMBER_ROUTE_CPU_FORWARD_MARK). On the CPU
    # column device='gpu' gets the DEVICE_GPU_ABSENT_TEXT core/member_host_door.mojo `member_host_new_admitted` gave it
    # after the admission, now before it. One pack and one compare, once per construction (and once per candidate of
    # a grid over such a base, model_selection/meta_admit_search.mojo `_meta_candidate`: metadata, never per fold)
    var device_refusal = member_route_device_refusal(schema_words_staged_on(e, keys, values).device)
    if device_refusal.byte_length() > 0:
        raise Error(device_refusal)
    if e.kind == META_ITERIMP:
        return _admit_iterimp(e, keys, values, nested)
    return _admit_rfe(e, keys, values, nested)


# ---------------------------------------------------------------- the finals
def _given(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], name: String) -> SchemaValue:
    """The final value of param `name`: the caller's, else the schema's default (None when neither)."""
    for k in range(len(keys)):  # small-loop(the caller's named values, once per param read at construction)
        if keys[k] == name:
            return values[k].copy()
    for j in range(len(e.params)):  # small-loop(the estimator's params)
        if e.params[j].name == name:
            return e.params[j].default_value.copy()
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _type_name(v: SchemaValue) -> String:
    """Python's type(v).__name__ of a value of this kind."""
    if v.kind == SCHEMA_VALUE_INT:
        return String("int")
    if v.kind == SCHEMA_VALUE_FLOAT:
        return String("float")
    if v.kind == SCHEMA_VALUE_BOOL:
        return String("bool")
    if v.kind == SCHEMA_VALUE_TEXT:
        return String("str")
    if v.kind == SCHEMA_VALUE_NONE:
        return String("NoneType")
    if v.kind == SCHEMA_VALUE_NUMBERS:
        return String("tuple")
    if v.kind == SCHEMA_VALUE_ARRAY:
        return String("ndarray")
    return String("list")


def _truthy(v: SchemaValue) -> Bool:
    """Python's truth of a value (the doors' `_truth`)."""
    if v.kind == SCHEMA_VALUE_NONE:
        return False
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_BOOL:
        return v.integer != 0
    if v.kind == SCHEMA_VALUE_FLOAT:
        return v.number != 0.0
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.byte_length() > 0
    if v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY:
        return len(v.numbers) > 0
    return True


def _number(v: SchemaValue, otherwise: Float64) -> Float64:
    """float(v), leniently: a value float() refuses gives `otherwise` (its fit stage refuses it in Python's words)."""
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_BOOL:
        return Float64(Int(v.integer))
    if v.kind == SCHEMA_VALUE_FLOAT:
        return v.number
    if v.kind == SCHEMA_VALUE_TEXT:
        try:
            return atof(String(v.text.strip()))
        except:
            return otherwise
    return otherwise


# lane lm1b (2026-12-07): `_repr_text` (a partial copy of repr(str) that escaped nothing) is the core's ONE helper,
# core/py_str_repr.mojo `py_str_repr`


def _py_int(v: SchemaValue) raises -> Int:
    """int(v) in Python's words (the doors' `py_call_typed(int, v)`): an int or bool as it is, a float truncated (NaN
    and infinities refused), a str parsed in base 10."""
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_BOOL:
        return Int(v.integer)
    if v.kind == SCHEMA_VALUE_FLOAT:
        if isnan(v.number):
            raise Error("ValueError: cannot convert float NaN to integer")
        if isinf(v.number):
            raise Error("OverflowError: cannot convert float infinity to integer")
        return Int(v.number)
    if v.kind == SCHEMA_VALUE_TEXT:
        try:
            return Int(atol(String(v.text.strip())))
        except:
            raise Error("ValueError: invalid literal for int() with base 10: " + py_str_repr(v.text))
    raise Error("TypeError: int() argument must be a string, a bytes-like object or a real number, not '"
                + _type_name(v) + "'")


# ---------------------------------------------------------------- RFE
struct _RfeBase(Movable):
    """What `_rfe_leaf` / `_rfe_meta` decide (the Python door's `RfeBase`): the importance block, squared, the
    tree / forest importance word, the words a first round raises, the kind's classifier, a dotted path's hops."""
    var block: Int
    var squared: Bool
    var importance_word: Bool
    var refusal: String
    var classifier: Bool
    var hops: List[Float64]

    def __init__(out self):
        self.block = 0
        self.squared = False
        self.importance_word = False
        self.refusal = String("")
        self.classifier = False
        self.hops = List[Float64]()


struct _Path(Movable):
    """A dotted importance_getter resolved once (the Python door's `RfeDottedPath`)."""
    var hops: List[Float64]
    var refusal: String
    var leaf_word: Bool
    var forward_block: Int

    def __init__(out self):
        self.hops = List[Float64]()
        self.refusal = String("")
        self.leaf_word = False
        self.forward_block = META_BLOCK_FORWARD


def _hop(kind: Int, name: String, mut field: String) -> Int:
    """bindings/member_rfe_boundary_door.mojo:283 `rfe_hop`, unchanged: the nested member a META kind's fitted
    attribute `name` is (-1: the last) and the constructor field holding its unfitted estimator; -2: none."""
    if (kind == META_RFE_CLASSIFIER or kind == META_RFE_REGRESSOR) and name == "estimator_":
        field = String("estimator")
        return 0
    if (kind == META_SEARCH_CLASSIFIER or kind == META_SEARCH_REGRESSOR) and name == "best_estimator_":
        field = String("estimator")
        return 0
    if (kind == META_STACK_CLASSIFIER or kind == META_STACK_REGRESSOR) and name == "final_estimator_":
        field = String("final_estimator")
        return -1
    if kind == META_FROZEN and name == "estimator":  # lane w931a: a FrozenEstimator has its estimator's attributes
        field = String("estimator")
        return 0
    if ((kind == META_SELF_TRAINING or kind == META_FIXED_THRESHOLD or kind == META_TUNED_THRESHOLD)
            and name == "estimator_"):  # lane w983: each holds its one fitted estimator under this name
        field = String("estimator")
        return 0
    return -2


def _pipe_hop(keys: List[String], values: List[SchemaValue], name: String, mut leaf: SchemaNested) -> Int:
    """The nested member of a fitted Pipeline that `named_steps.<name>` is, and what that step was made as (`leaf`); -2: no
    fitted step of that name. The fitted steps alone are members, in order (ensemble/meta_admit_pipeline.mojo). Once per
    construction."""
    for k in range(len(keys)):  # small-loop(the Pipeline's named values)
        if keys[k] != "steps" or values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            continue
        var at = 0
        for s in range(min(len(values[k].handles), len(values[k].nested))):  # small-loop(the steps)
            var h = Int(values[k].handles[s])
            if h == SCHEMA_HANDLE_DROP or h == SCHEMA_HANDLE_PASSTHROUGH:
                continue
            if s < len(values[k].keys) and values[k].keys[s] == name:
                leaf = values[k].nested[s].copy()
                return at
            at += 1
    return -2


def _dotted(clone: MetaNested, getter: String) raises -> _Path:
    """bindings/member_rfe_boundary_door.mojo:328 `rfe_dotted_path` (its words) over the nested META `clone`, as many steps
    as the path names (lane w983: it was followed one step), a Pipeline's `named_steps.<name>` one of them: each step is
    the nested value of its field as the META was made (`SchemaNested`: class, family, kind, kind-exact mask), the next
    one's settings those of that nested state; the last one's block by `rfe_member_source_named` (squared: the attribute
    path squares it). The hops are the forwarded export's (ensemble/ensemble_member.mojo META_BLOCK_FORWARD)."""
    var parts = getter.split(".")
    var count = len(parts)
    var path = _Path()
    var leaf = SchemaNested()
    var keys = clone.keys.copy()
    var values = clone.values.copy()
    var family = clone.plan.family
    var kind = clone.plan.kind
    var owner = clone.name.copy()
    var s = 0
    while True:  # small-loop(the path's steps, once per construction)
        var step = String(parts[s])
        var at = -2
        if family == MEMBER_FAMILY_ENSEMBLE and s + 1 < count:
            if (kind == META_PIPE_CLASSIFIER or kind == META_PIPE_REGRESSOR) and step == "named_steps":
                if s + 2 < count:
                    at = _pipe_hop(keys, values, String(parts[s + 1]), leaf)
                    s += 1
            else:
                var field = String("")
                at = _hop(kind, step, field)
                var found = False
                for k in range(len(keys)):  # small-loop(the nested META's named values)
                    if (at >= -1 and keys[k] == field and values[k].kind == SCHEMA_VALUE_ESTIMATOR
                            and len(values[k].nested) > 0):
                        leaf = values[k].nested[0].copy()
                        found = True
                if not found:
                    at = -2  # None (a default estimator): not one fitted estimator the step names, as in Python
        if at < -1:
            raise Error("TypeError: mojolearn: RFE importance_getter '" + getter + "': '" + step + "' of " + owner
                        + " is not one fitted estimator RFE can follow natively (best_estimator_ of a search, estimator_ "
                        + "of an RFE, final_estimator_ of a stacking estimator, named_steps.<name> of a Pipeline)")
        path.hops.append(Float64(at))
        s += 1
        if s >= count - 1:
            break
        var below = member_state_find_held(Int(leaf.handle))
        keys = below[].record.keys.copy()
        values = below[].record.values.copy()
        family = leaf.family
        kind = leaf.kind
        owner = leaf.name.copy()
    var leaf_name = String(parts[count - 1])
    var leaf_why = ("TypeError: mojolearn: RFE importance_getter '" + getter + "': " + leaf.name
                    + " has no native member that fits and exports its fitted state")
    if (leaf.family < 0 or leaf.family == MEMBER_FAMILY_ENSEMBLE
            or (leaf.mask & (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT)) != (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT)):
        raise Error(leaf_why)
    var mask = leaf.mask
    if (leaf.family == MEMBER_FAMILY_TREE or leaf.family == MEMBER_FAMILY_FOREST) and (
            leaf_name == "feature_importances_" or leaf_name == "auto"):
        # the leaf computes its importances when its importance word asks (core/forest_member_run.mojo
        # `_capabilities`: MEMBER_CAN_IMPORTANCES with the word); the Python door asks the mask with the word set
        mask |= MEMBER_CAN_IMPORTANCES
        path.leaf_word = True
    var source = rfe_member_source_named(leaf.family, leaf.kind, mask, leaf_name, leaf.name)
    if source.block >= RFE_COMPUTED_BAYES_SIGMA:
        raise Error("TypeError: mojolearn: RFE importance_getter '" + getter + "' is not one fitted estimator RFE can "
                    + "follow natively (a computed attribute of a nested estimator)")
    var plain = rfe_block_of(source.block)
    path.hops.append(Float64(plain))
    path.forward_block = META_BLOCK_FORWARD + (source.block - plain)
    path.refusal = source.refusal.copy()
    return path^


def _rfe_leaf(mut clone: MetaNested, getter: String) raises -> _RfeBase:
    """A LEAF estimator, the RFE door's raising admission (bindings/member_rfe_boundary_door.mojo:186-279)."""
    var name = clone.name.copy()
    if name == "Cholesky" or name == "HostCholesky":
        # its fit(A) takes no y; scikit-learn's RFE calls fit(X, y) (:207-209)
        raise Error("TypeError: Cholesky.fit() takes 2 positional arguments but 3 were given")
    var family = clone.plan.family
    var kind = clone.plan.kind
    var base = _RfeBase()
    if ((family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_FOREST)
            and (getter == "auto" or getter == "feature_importances_")
            and len(clone.plan.params) > META_LEAF_IMPORTANCE_WORD):
        clone.plan.params[META_LEAF_IMPORTANCE_WORD] = 1.0
        base.importance_word = True
    # the mask of THIS kind with the word set (one state minted, asked and released), once per construction
    var mask = member_kind_capabilities(clone.plan)
    if ((mask & MEMBER_CAN_CLASSIFIER) != 0) != clone.classifier():
        raise Error("TypeError: mojolearn: RFE: " + name + "'s native member kind and its estimator type disagree")
    if (mask & MEMBER_CAN_FIT) == 0 or (mask & MEMBER_CAN_EXPORT) == 0:
        raise Error("TypeError: mojolearn: RFE requires an estimator whose native member fits and exports its fitted "
                    + "state; " + name + "'s does not")
    var source = rfe_member_source_named(family, kind, mask, getter, name)
    var p = clone.plan.params.copy()
    if family == MEMBER_FAMILY_XCLUSTER and kind == 4 and getter == "cluster_centers_" and len(p) > 7 and p[7] != 0.0:
        # an affinity='precomputed' AffinityPropagation publishes no cluster_centers_ (:249-254)
        source = RfeSource(0, False, "AttributeError: '" + name + "' object has no attribute 'cluster_centers_'")
    if (family == MEMBER_FAMILY_DISCRIMINANT and kind == 0 and getter == "covariance_" and len(p) > 5
            and p[1] == 0.0 and p[5] == 0.0):
        # LDA 'svd' without store_covariance (:259-262)
        source = RfeSource(0, False, "AttributeError: '" + name + "' object has no attribute 'covariance_'")
    if family == MEMBER_FAMILY_XDECOMP and kind == 14 and getter == "precision_" and len(p) > 5 and p[5] == 0.0:
        # MinCovDet / EllipticEnvelope without store_precision (:263-265)
        source = RfeSource(0, False, "AttributeError: 'NoneType' object has no attribute 'ndim'")
    base.refusal = source.refusal.copy()
    base.block = source.block
    base.squared = source.squared
    base.classifier = clone.classifier()
    clone.mask = mask  # the store keeps the mask asked with the word (the Python admission's `base.mask`)
    return base^


def _rfe_meta(clone: MetaNested, getter: String) raises -> _RfeBase:
    """A META estimator or a dotted getter (bindings/prep_select_native_door.mojo:116-191 `_rfe_meta_base`): its
    kind-exact mask fits and exports; the classifier is the META kind's; a dotted path's hops (the leaf's importance
    word in the clone's plan entry, `meta_plan_leaf_importances`), else the words a first round raises."""
    var dotted = getter.find(".") >= 0
    var path = _Path()
    if dotted:
        path = _dotted(clone, getter)
    elif clone.plan.family == MEMBER_FAMILY_ENSEMBLE and clone.plan.kind == META_FROZEN:
        # lane w931a: a FrozenEstimator's attributes are its estimator's (scikit-learn's `__getattr__`), 'auto' too
        path = _dotted(clone, "estimator." + getter)
        dotted = True
    var words = ("TypeError: mojolearn: RFE requires an estimator whose native member fits and exports its fitted "
                 + "state; " + clone.name + " has none")
    var mask = clone.mask
    if (dotted and clone.plan.family != MEMBER_FAMILY_ENSEMBLE) or (mask & MEMBER_CAN_FIT) == 0 or (
            mask & MEMBER_CAN_EXPORT) == 0:
        raise Error(words)
    var base = _RfeBase()
    base.classifier = (mask & MEMBER_CAN_CLASSIFIER) != 0
    if dotted:
        if path.leaf_word and not meta_plan_leaf_importances(clone.plan, path.hops):
            raise Error(words)
        base.refusal = path.refusal.copy()
        base.block = path.forward_block
        base.squared = True
        base.hops = path.hops.copy()
    elif getter == "auto":
        base.refusal = String(RFE_NO_IMPORTANCES)
    else:
        base.refusal = "AttributeError: '" + clone.name + "' object has no attribute '" + getter + "'"
    return base^


def _rfe_counts(e: SchemaEstimator, keys: List[String], values: List[SchemaValue]) raises -> List[Float64]:
    """bindings/member_rfe_boundary_door.mojo:422 `rfe_count_words`: [select kind, fraction, count, step is a
    fraction, step value, step count]; int()'s refusals in Python's words, in the door's order."""
    var nsel = _given(e, keys, values, String("n_features_to_select"))
    var nsel_kind = RFE_SELECT_COUNT
    var fraction = 0.0
    var count = 0
    if nsel.kind == SCHEMA_VALUE_NONE:
        nsel_kind = RFE_SELECT_HALF
    elif nsel.kind == SCHEMA_VALUE_FLOAT and nsel.number > 0.0 and nsel.number < 1.0:
        nsel_kind = RFE_SELECT_FRACTION
        fraction = nsel.number
    else:
        count = _py_int(nsel)
    var step = _given(e, keys, values, String("step"))
    var step_fraction = step.kind == SCHEMA_VALUE_FLOAT and step.number < 1.0
    var step_value = 0.0
    var step_count = 0
    if step_fraction:
        step_value = step.number
    else:
        step_count = _py_int(step)
    var words: List[Float64] = [Float64(nsel_kind), fraction, Float64(count), 1.0 if step_fraction else 0.0,
                                step_value, Float64(step_count)]
    return words^


def _rfe_weights_words(clone: MetaNested, mask: Int) -> String:
    """The words RFE.fit raises for sample_weight its estimator's member does not read
    (bindings/member_rfe_boundary_door.mojo:597-612 `rfe_member_fit_params`): the estimator's class; empty when the
    member reads sample weights. Raised by the
    RFE kind's FIT (core/ensemble_member.mojo `_rfe_check`, SHARED NEED 7 of audit-p3-e1d). (Lane w707a) every tree and
    forest reads them, the out-of-bag RandomForestRegressor included: its own refusal words are gone."""
    if (mask & MEMBER_CAN_SAMPLE_WEIGHT) != 0:
        return String("")
    # lane fix-round2: the old package's words (bindings/mojolearn/tests/test_native_prep_no_callbacks.py:167 at
    # 216b2387dc: RFE(LinearDiscriminantAnalysis()).fit(X, y, sample_weight=...) raised TypeError "unexpected keyword
    # argument 'sample_weight'", as scikit-learn's RFE does for an estimator whose fit takes no sample_weight), in
    # Python's form for a fit without the keyword (core/member_fit_arrays.mojo:219). It said NotImplementedError.
    return "TypeError: " + clone.name + ".fit() got an unexpected keyword argument 'sample_weight'"


# nested-meta AUDIT H (2026-12-09): `_rfe_cw_dict` (RFE's construction refusal of an estimator made with a class_weight
# DICT) is deleted: the RFE fit reads the dict over its labels (core/member_host_door.mojo `_nested_cw_codes`, the codes
# spec after the forwarded fit words; ensemble/ensemble_member.mojo `_fit_rfe` writes the table once per fit). A
# refusal, not an experiment arm: no tombstone.


def _admit_rfe(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
               mut nested: List[MetaNested]) raises -> MemberPlan:
    """THE RFE KIND's admission (module note; bindings/member_ensemble_boundary_door.mojo:6889-6974 `_admit_rfe`).

    WHEN (audit-p3-e1d): every refusal the Python RFE raises at FIT is raised by the C state's FIT in the same place:
    a value that is not an estimator by the schema's fit stage (core/schema/ensemble_select.json `estimator`, before
    X; the plan here is a placeholder whose FIT refuses first, `meta_plan_refuse`), int() of n_features_to_select /
    step after X (META_RFE_DOOR_COUNTS), the estimator's admission after step's check (META_RFE_DOOR_STEP), and the
    sample_weight words of an estimator that reads none (`_rfe_weights_words`): core/ensemble_member.mojo
    `meta_plan_rfe_door` / `_rfe_check` (SHARED NEED 7). Only the C ABI's own words raise here (a stale or foreign
    handle: `meta_nested_of_handle`; a class_weight dict: c_pending)."""
    var estimator = _given(e, keys, values, String("estimator"))
    if estimator.kind != SCHEMA_VALUE_ESTIMATOR:
        # the schema's fit stage refuses it before X in bindings/prep_native_estimator_door.mojo:83
        # `prep_estimator_admit`'s words; this placeholder holds no member and its FIT raises the same words first
        var none = List[MetaNested]()
        var placeholder = meta_admit_plan(META_RFE_REGRESSOR, 0.0, 0, 0, False, none, List[Float64](), List[Int](),
                                          List[Float64](length=META_RFE_WORDS, fill=0.0), List[List[Int32]](),
                                          List[List[Int32]]())
        try:
            # (lane w550-a2: in the class's own name; SelectFromModel, RFECV and SequentialFeatureSelector share it)
            meta_plan_refuse(meta_admit_handle(placeholder),
                             "TypeError: mojolearn: " + e.name + " requires a mojolearn estimator; got "
                             + _type_name(estimator), False)
        except error:
            meta_admit_release(placeholder)
            raise error^
        return placeholder^  # its device-work address: `meta_admit_plan`'s (lane p3-e0b)
    # a nested search is taken (`search_ok`): its plan here is a placeholder, admitted again at each RFE fit
    # (ensemble/meta_admit_named.mojo `meta_rfe_renew`)
    # (`carrier_ok`: so is a meta-estimator over a search, a Pipeline that ends in one: the same fit-time admission)
    var clone = meta_nested_of_handle(Int(estimator.integer), 0, True, True)
    return meta_admit_rfe_over(e, keys, values, clone^, nested)


def meta_admit_rfe_over(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], var clone: MetaNested,
                        mut nested: List[MetaNested]) raises -> MemberPlan:
    """THE RFE KIND's admission over its estimator's clone `clone` (split out of `_admit_rfe` by lane w4-core-owed, so
    the fit-time admission of an RFE over a search, ensemble/meta_admit_named.mojo `meta_rfe_renew`, admits it again
    over the search's fit plan): its counts' words, the getter, then the tail (`_admit_rfe_with`). No carrier: the
    selectors' fit-time admission hands theirs (`meta_admit_selector_over`)."""
    return meta_admit_selector_over(e, keys, values, clone^, List[MetaNested](), nested)


def selector_mode(name: String) -> Int:
    """The selector a schema estimator of the RFE kind is (lane w550-a2; x_prep/rfe_fit_words.mojo RFE_MODE_*), by its
    class name: SelectFromModel, RFECV, SequentialFeatureSelector, else RFE. A few compares, once per admission."""
    if name == "SelectFromModel":
        return RFE_MODE_FROM_MODEL
    if name == "RFECV":
        return RFE_MODE_CV
    if name == "SequentialFeatureSelector":
        return RFE_MODE_SEQUENTIAL
    return RFE_MODE_RFE


def meta_admit_selector_over(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], var clone: MetaNested,
                             var carriers: List[MetaNested], mut nested: List[MetaNested]) raises -> MemberPlan:
    """THE RFE KIND's admission over its estimator's clone, for RFE and the selectors on its body (lane w550-a2): the
    counts' words (RFE and RFECV read step; SelectFromModel and SequentialFeatureSelector eliminate by no step: half,
    step 1, never read), the getter, the selector's tail (`_selector_tail`: its words, or its refusal kept for the fit,
    as int()'s are), then `_admit_rfe_with` with `carriers` (RFECV's / SequentialFeatureSelector's cross-validation
    carrier, the fit-time admission's: base plan 1) after the clone. Once per construction or fit-time admission."""
    var mode = selector_mode(e.name)
    var g = _given(e, keys, values, String("importance_getter"))
    # a getter that is not a str is refused by its fit stage (core/schema/ensemble_select.json), in the door's words
    var getter = g.text.copy() if g.kind == SCHEMA_VALUE_TEXT else String("auto")
    var door = String("")
    var door_at = 0
    var words: List[Float64] = [Float64(RFE_SELECT_HALF), 0.0, 0.0, 0.0, 0.0, 1.0]
    if mode == RFE_MODE_RFE or mode == RFE_MODE_CV:
        try:
            words = _rfe_counts(e, keys, values)
        except error:
            door = String(error)  # int()'s words, raised by FIT after X, before n_features_to_select is resolved
            door_at = META_RFE_DOOR_COUNTS
    var tail = List[Float64]()
    if mode != RFE_MODE_RFE:
        var late = String("")
        try:
            tail = _selector_tail(e, keys, values, clone, mode, late)
        except error:
            # the selector's own refusal of a parameter value (scikit-learn's `_parameter_constraints`, checked by its
            # fit), raised by FIT
            if door_at == 0:
                door = String(error)
                door_at = META_RFE_DOOR_COUNTS
            tail = List[Float64](length=7, fill=0.0)  # the longest tail (SelectFromModel's, prefit 0)
            tail[0] = Float64(mode)
        if late.byte_length() > 0 and door_at == 0:
            # a threshold string `_calculate_threshold` refuses: scikit-learn's fit succeeds and the read of the mask
            # raises (transform, inverse_transform, get_support, threshold_): ensemble/ensemble_member.mojo
            # META_RFE_DOOR_MASK
            door = late^
            door_at = META_RFE_DOOR_MASK
    if mode == RFE_MODE_CV and len(carriers) == 0 and door_at != META_RFE_DOOR_COUNTS:
        # RFECV's construction (or a loaded model's): its scorer and splitter from its saved parameters
        carriers.append(_construction_carrier(keys, values, clone))
    return _admit_rfe_with(clone^, getter, door^, door_at, words^, nested, tail^, carriers^)


def selector_carrier_keys(keys: List[String], values: List[SchemaValue], cv_mode: Bool, classifier: Bool,
                          mut carrier_keys: List[String], mut carrier_values: List[SchemaValue]):
    """THE CARRIER'S NAMED VALUES, ONE BODY (lane w550-a2a; its users: the construction carrier of an RFECV,
    `_construction_carrier`, and the fit-time carrier of RFECV and SequentialFeatureSelector, ensemble/
    meta_admit_named.mojo `_selector_renew`): a GridSearchCV over the selector's estimator with its cv, scoring and
    n_jobs and refit=False. THE SCORER (scikit-learn 1.9.1 _rfe.py `RFECV._get_scorer`): RFECV's scoring None is
    "accuracy" for a classifier and "r2" otherwise, never the estimator's own score; SequentialFeatureSelector hands its
    scoring to cross_val_score as given (None: the estimator's own score, the search's None). Once per admission."""
    var default_scoring = String("accuracy") if classifier else String("r2")
    var scored = False
    for i in range(len(keys)):  # small-loop(the selector's named values: its estimator, cv, scoring, n_jobs)
        ref key = keys[i]
        if key == "estimator" or key == "cv" or key == "scoring" or key == "n_jobs":
            carrier_keys.append(key.copy())
            if key == "scoring" and cv_mode and values[i].kind == SCHEMA_VALUE_NONE:
                carrier_values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, default_scoring.copy()))
            else:
                carrier_values.append(values[i].copy())
            if key == "scoring":
                scored = True
    if cv_mode and not scored:
        carrier_keys.append(String("scoring"))
        carrier_values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, default_scoring.copy()))
    carrier_keys.append(String("refit"))
    carrier_values.append(SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("")))


def _construction_carrier(keys: List[String], values: List[SchemaValue], clone: MetaNested) raises -> MetaNested:
    """RFECV's CONSTRUCTION CARRIER (lane w550-a2a): the GridSearchCV over its estimator with its cv and scoring
    (`selector_carrier_keys`), made by name and taken as a nested clone, its C state freed. Base plan 1 of every RFECV
    state made from this plan, so a state that was never fitted in this process (a loaded model) has the search
    `_call_rfe` scores through; a construction plan holds no scorer (scoring None), so a loaded RFECV's score puts the
    saved fit's scorer into it (ensemble/ensemble_member.mojo META_BLOCK_SCORER); each fit admits a fresh carrier over
    it (ensemble/meta_admit_named.mojo `_selector_renew`). Once per construction."""
    var index = schema_find(String("GridSearchCV"))
    if index < 0:
        raise Error("RuntimeError: mojolearn core: no estimator named 'GridSearchCV' in this library's schema")
    var carrier_keys = List[String]()
    var carrier_values = List[SchemaValue]()
    selector_carrier_keys(keys, values, True, clone.classifier(), carrier_keys, carrier_values)
    # lane w696: the carrier is the search kind's CONSTRUCTION ADMISSION itself (model_selection/meta_admit_search.mojo
    # `meta_admit_search`: the plan a GridSearchCV state made by name holds, which `meta_nested_of_handle` read back),
    # its plan store entry adopted by the RFECV's (`owned`, as ensemble/meta_admit_named.mojo `_selector_renew` hands its
    # fit-time carrier). It was a GridSearchCV state made by name through `meta_named_state`, the LEAF construction,
    # which refuses every meta-estimator ("GridSearchCV is a meta-estimator: it is made with its nested estimators'
    # state handles ..."): every RFECV construction was refused in GridSearchCV's name. The META construction by name
    # is not called here: it reaches this admission again (core/member_host_params.mojo `member_host_meta_new_named`
    # -> ensemble/meta_admit_named.mojo `meta_admit_named`), a call cycle AGENTS.md part 6 forbids; the search
    # admission reaches no selector admission. Once per construction
    ref search_e = schema_estimator_ref(index)[]
    var inner = List[MetaNested]()
    var plan = meta_admit_search(search_e, carrier_keys, carrier_values, inner)
    var mask = 0
    try:
        mask = member_kind_capabilities(plan)
    except error:
        meta_admit_release(plan)
        raise error^
    var nested = MetaNested(plan.copy(), mask)
    nested.index = index
    nested.name = String("GridSearchCV")
    nested.keys = carrier_keys^
    nested.values = carrier_values^
    nested.owned.append(meta_admit_handle(plan))  # the RFECV's plan store entry adopts it (`meta_admit_plan`)
    return nested^


def _isclose_one(v: Float64) -> Bool:
    """numpy's isclose(v, 1.0) (rtol 1e-5, atol 1e-8)."""
    return abs(v - 1.0) <= 1e-8 + 1e-5


def _clone_value(clone: MetaNested, name: String) -> SchemaValue:
    """The clone's own named value `name` (its settings as given), else None."""
    for i in range(len(clone.keys)):  # small-loop(the nested estimator's named values)
        if clone.keys[i] == name:
            return clone.values[i].copy()
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _all_close_one(v: SchemaValue) -> Bool:
    """Every value of an l1_ratio setting (a number or a list) isclose to 1."""
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_BOOL or v.kind == SCHEMA_VALUE_FLOAT:
        return _isclose_one(_number(v, 0.0))
    if v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY:
        if len(v.numbers) == 0:
            return False
        for i in range(len(v.numbers)):  # small-loop(the setting's values)
            if not _isclose_one(v.numbers[i]):
                return False
        return True
    return False


def _l1_default(clone: MetaNested) -> Bool:
    """scikit-learn's `_calculate_threshold` with threshold None, the part known before the fit: 1e-5 for penalty 'l1',
    a Lasso, or an ElasticNet or LogisticRegression whose l1_ratio isclose 1. An ElasticNetCV is decided by its FITTED
    l1_ratio_ (SELECT_THRESHOLD_FITTED_L1, `_selector_tail`); a LogisticRegressionCV's fitted l1_ratio_ is None here
    (only its l2 penalty is implemented: core/schema/xlinear.json), which is not close to 1, so it takes 'mean' unless
    its penalty is 'l1'. Everything else: 'mean'."""
    var penalty = _clone_value(clone, String("penalty"))
    if penalty.kind == SCHEMA_VALUE_TEXT and penalty.text == "l1":
        return True
    if clone.name.find("Lasso") >= 0:
        return True
    if clone.name == "ElasticNet" or clone.name == "LogisticRegression":
        var r = _clone_value(clone, String("l1_ratio"))
        return r.kind != SCHEMA_VALUE_NONE and _all_close_one(r)
    return False


def _float_text(text: String) raises -> Float64:
    """Python's float(text) in its words (`schema_parse_float`)."""
    var parsed = schema_parse_float(text)
    if not parsed.ok:
        raise Error("ValueError: could not convert string to float: " + py_str_repr(text))
    return parsed.number


def _threshold_words(text: String, mut words: List[Float64]) raises:
    """A str threshold as `_calculate_threshold` reads it, into [kind, scale, number]: 'mean' / 'median', or
    '<scale>*<reference>' (one '*': Python's two-name unpacking; float() of the stripped scale; the stripped reference
    'mean' or 'median'), in scikit-learn's words otherwise."""
    var star = text.find("*")
    if star < 0:
        if text == "mean":
            words[0] = Float64(SELECT_THRESHOLD_MEAN)
        elif text == "median":
            words[0] = Float64(SELECT_THRESHOLD_MEDIAN)
        else:
            raise Error("ValueError: Expected threshold='mean' or threshold='median' got " + text)
        return
    var parts = text.split("*")
    if len(parts) != 2:
        raise Error("ValueError: too many values to unpack (expected 2, got " + String(len(parts)) + ")")
    words[1] = _float_text(String(String(parts[0]).strip()))
    var reference = String(String(parts[1]).strip())
    if reference == "median":
        words[0] = Float64(SELECT_THRESHOLD_MEDIAN)
    elif reference == "mean":
        words[0] = Float64(SELECT_THRESHOLD_MEAN)
    else:
        raise Error("ValueError: Unknown reference: " + reference)


def _selector_tail(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], clone: MetaNested,
                   mode: Int, mut late: String) raises -> List[Float64]:
    """The selector's tail words (ensemble/ensemble_member.mojo META_RFE_P0 note) from its checked named values (the
    schema's stages refused every value of a wrong type or range in scikit-learn's words): SelectFromModel's threshold
    (None resolved by the estimator: `_l1_default`), norm_order, max_features and prefit (lane w931: the fitted
    estimator is adopted after the construction, core/member_host_params.mojo `member_host_adopt_fitted`); RFECV's
    min_features_to_select; SequentialFeatureSelector's n_features_to_select, tol and direction. Once per admission."""
    var tail: List[Float64] = [Float64(mode)]
    if mode == RFE_MODE_FROM_MODEL:
        var t = _given(e, keys, values, String("threshold"))
        var words: List[Float64] = [Float64(SELECT_THRESHOLD_NUMBER), 1.0, 0.0]
        if t.kind == SCHEMA_VALUE_NONE:
            if _l1_default(clone):
                words[2] = 1e-5
            elif clone.name == "ElasticNetCV":
                words[0] = Float64(SELECT_THRESHOLD_FITTED_L1)  # its fitted l1_ratio_ decides (x_prep `_from_model_run`)
            else:
                words[0] = Float64(SELECT_THRESHOLD_MEAN)
        elif t.kind == SCHEMA_VALUE_TEXT:
            try:
                _threshold_words(t.text, words)
            except error:
                late = String(error)  # raised where scikit-learn reads the mask, not by the fit (the caller)
                words = [Float64(SELECT_THRESHOLD_NUMBER), 1.0, 0.0]
        else:
            words[2] = _number(t, 0.0)
        for i in range(3):  # small-loop(the threshold's three words)
            tail.append(words[i])
        # scikit-learn's constraints: norm_order an int <= -1 or >= 1, or +-inf; max_features None or an int >= 0
        var no = _given(e, keys, values, String("norm_order"))
        var order = _number(no, 0.0)
        var integral = no.kind == SCHEMA_VALUE_INT or no.kind == SCHEMA_VALUE_BOOL
        if not ((integral and (order <= -1.0 or order >= 1.0)) or (no.kind == SCHEMA_VALUE_FLOAT and isinf(order))):
            raise Error("ValueError: The 'norm_order' parameter of SelectFromModel must be an int in the range "
                        + "(-inf, -1], an int in the range [1, inf) or a float among {inf, -inf}. Got "
                        + schema_repr(no) + " instead.")
        tail.append(order)
        var m = _given(e, keys, values, String("max_features"))
        if m.kind == SCHEMA_VALUE_NONE:
            tail.append(-1.0)
        elif (m.kind == SCHEMA_VALUE_INT or m.kind == SCHEMA_VALUE_BOOL) and m.integer >= 0:
            tail.append(Float64(Int(m.integer)))
        else:
            raise Error("ValueError: The 'max_features' parameter of SelectFromModel must be an int in the range "
                        + "[0, inf), a callable or None. Got " + schema_repr(m) + " instead.")
        tail.append(1.0 if _truthy(_given(e, keys, values, String("prefit"))) else 0.0)  # META_RFE_PREFIT
    elif mode == RFE_MODE_CV:
        tail.append(Float64(_py_int(_given(e, keys, values, String("min_features_to_select")))))
    elif mode == RFE_MODE_SEQUENTIAL:
        # scikit-learn's constraints, in its words: n_features_to_select 'auto', a float in (0, 1] or an int > 0; tol
        # None or a finite float; direction 'forward' or 'backward'
        var nf = _given(e, keys, values, String("n_features_to_select"))
        var nf_ok = ((nf.kind == SCHEMA_VALUE_TEXT and nf.text == "auto")
                     or (nf.kind == SCHEMA_VALUE_FLOAT and nf.number > 0.0 and nf.number <= 1.0)
                     or ((nf.kind == SCHEMA_VALUE_INT or nf.kind == SCHEMA_VALUE_BOOL) and nf.integer > 0))
        if not nf_ok:
            raise Error("ValueError: The 'n_features_to_select' parameter of SequentialFeatureSelector must be a str "
                        + "among {'auto'}, a float in the range (0.0, 1.0] or an int in the range (0, inf). Got "
                        + schema_repr(nf) + " instead.")
        if nf.kind == SCHEMA_VALUE_TEXT:
            tail.append(Float64(META_SFS_AUTO))
            tail.append(0.0)
        elif nf.kind == SCHEMA_VALUE_FLOAT:
            tail.append(Float64(META_SFS_FRACTION))
            tail.append(nf.number)
        else:
            tail.append(Float64(META_SFS_COUNT))
            tail.append(Float64(Int(nf.integer)))
        var tol = _given(e, keys, values, String("tol"))
        var tol_ok = (tol.kind == SCHEMA_VALUE_NONE or tol.kind == SCHEMA_VALUE_INT or tol.kind == SCHEMA_VALUE_BOOL
                      or (tol.kind == SCHEMA_VALUE_FLOAT and not isnan(tol.number) and not isinf(tol.number)))
        if not tol_ok:
            raise Error("ValueError: The 'tol' parameter of SequentialFeatureSelector must be None or a float in the "
                        + "range (-inf, inf). Got " + schema_repr(tol) + " instead.")
        tail.append(0.0 if tol.kind == SCHEMA_VALUE_NONE else 1.0)
        tail.append(0.0 if tol.kind == SCHEMA_VALUE_NONE else _number(tol, 0.0))
        var direction = _given(e, keys, values, String("direction"))
        if not (direction.kind == SCHEMA_VALUE_TEXT and (direction.text == "forward" or direction.text == "backward")):
            raise Error("ValueError: The 'direction' parameter of SequentialFeatureSelector must be a str among "
                        + "{'forward', 'backward'}. Got " + schema_repr(direction) + " instead.")
        tail.append(1.0 if direction.text == "backward" else 0.0)
    return tail^


def _admit_rfe_with(var clone: MetaNested, getter: String, var door: String, var door_at: Int,
                    var words: List[Float64], mut nested: List[MetaNested], var tail: List[Float64],
                    var carriers: List[MetaNested]) raises -> MemberPlan:
    """THE RFE KIND's admission tail over its estimator's clone (unchanged but for the search mark): a search clone
    marks the plan's flag word (NEW word 2, read by no RFE path; core/meta_words.mojo `meta_rfe_renews`).
    Lane w550-a2: the selector's `tail` after the eleven words (empty: RFE), its `carriers` nested after the clone;
    RFECV and SequentialFeatureSelector mark the flag word too (their carrier is admitted at each fit:
    ensemble/meta_admit_named.mojo `meta_rfe_renew`); SequentialFeatureSelector reads no importances (its estimator is
    not admitted for them)."""
    var mode = Int(tail[0]) if len(tail) > 0 else RFE_MODE_RFE
    # what each fit admits again (core/meta_words.mojo META_RFE_RENEW_SEARCH ..): once here, read by `meta_rfe_renew`
    var renews = 0.0
    if clone.plan.family == MEMBER_FAMILY_ENSEMBLE and (clone.plan.kind == META_SEARCH_CLASSIFIER
                                                        or clone.plan.kind == META_SEARCH_REGRESSOR
                                                        or meta_carrier_renews(clone.plan)):
        renews = META_RFE_RENEW_SEARCH
    if mode == RFE_MODE_CV or mode == RFE_MODE_SEQUENTIAL:
        renews = META_RFE_RENEW_CARRIER
    var prefit = mode == RFE_MODE_FROM_MODEL and tail[len(tail) - 1] != 0.0
    if prefit:
        renews = META_RFE_PREFIT_FIT  # lane w931: its fits take the adopted estimator's classes (`meta_rfe_renew`)
    var base = _RfeBase()
    base.classifier = clone.classifier()
    try:
        if mode == RFE_MODE_SEQUENTIAL:
            pass  # scored by cross-validation only: no importance source
        elif clone.plan.family == MEMBER_FAMILY_ENSEMBLE or getter.find(".") >= 0:
            base = _rfe_meta(clone, getter)
        else:
            base = _rfe_leaf(clone, getter)
    except error:
        # the estimator's admission words, raised by FIT after step's check (the door's `_rfe_member` :262-270
        # follows `rfe_step_count` :655); int()'s words, when there are any, come first
        if door_at == 0:
            door = String(error)
            door_at = META_RFE_DOOR_STEP
    if prefit and base.refusal == String(RFE_NO_IMPORTANCES):
        # lane w931a: scikit-learn's words of the mask's read (feature_selection/_base.py `_get_feature_importances`)
        base.refusal = ("ValueError: when `importance_getter=='auto'`, the underlying estimator " + clone.name
                        + " should have `coef_` or `feature_importances_` attribute. Either pass a fitted estimator to "
                        + "feature selector or call fit before calling transform.")
    var weights = _rfe_weights_words(clone, clone.mask)
    var entries = meta_route_entries()
    var run = entries.prep
    words.append(Float64(base.block))
    words.append(1.0 if base.squared else 0.0)
    words.append(1.0 if base.importance_word else 0.0)
    words.append(1.0 if xprep_r3("work") else 0.0)
    words.append(1.0 if (run.dev_store and run.has_ranges) else 0.0)
    for i in range(len(tail)):  # small-loop(the selector's tail words, lane w550-a2)
        words.append(tail[i])
    var kind = META_RFE_CLASSIFIER if base.classifier else META_RFE_REGRESSOR
    nested.append(clone^)
    for i in range(len(carriers)):  # small-loop(the selector's cross-validation carrier: base plan 1)
        nested.append(carriers[i].copy())
    # the plan store entry adopts the clone's own clones (a nested META's); on a raise everything is released
    var plan = meta_admit_plan(kind, renews, 0, 0, False, nested, List[Float64](), List[Int](), words^,
                               List[List[Int32]](), List[List[Int32]]())
    if renews == META_RFE_RENEW_SEARCH or renews == META_RFE_RENEW_CARRIER:
        # lane w983 (and, lane w1001, a selector whose own cross-validation each fit admits, `_selector_renewed`): a carrier of a search to the meta-estimator around it too, whose fit admits that search again with
        # the others below it (model_selection/meta_admit_search.mojo `_renew_carriers_deep`)
        plan.params[META_PARAM_SERVING] = META_PARAM_RENEW_NESTED
    try:
        meta_plan_rfe(meta_admit_handle(plan), run, base.refusal.copy(), base.hops.copy())
        # the Python fit's words for the values this construction took, raised by FIT where the door raises them
        # (core/ensemble_member.mojo `meta_plan_rfe_door`, SHARED NEED 7 of audit-p3-e1d)
        meta_plan_rfe_door(meta_admit_handle(plan), door^, door_at, weights^)
    except error:
        meta_admit_release(plan)
        raise error^
    # THE DEVICE-WORK LOCK: set by core/meta_admit.mojo `meta_admit_plan` for every META kind (lane p3-e0b)
    return plan^


# ---------------------------------------------------------------- IterativeImputer
def _code(v: SchemaValue, spellings: List[String]) -> Int:
    """The index of a text value among `spellings` (0 when it is none of them: its fit stage refuses it)."""
    if v.kind != SCHEMA_VALUE_TEXT:
        return 0
    for s in range(len(spellings)):  # small-loop(a param's spellings)
        if spellings[s] == v.text:
            return s
    return 0


def _bound_words(v: SchemaValue, default: Float64, mut words: List[Float64]):
    """min_value / max_value (bindings/prep_iterimp_native_door.mojo:218 `_per_bound`): a list or array as given
    (count, then its values), else one number for every column (-1, then the number)."""
    if v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY:
        words.append(Float64(len(v.numbers)))
        for k in range(len(v.numbers)):  # small-loop(the per-column bounds, once per construction)
            words.append(v.numbers[k])
        return
    words.append(-1.0)
    words.append(default if v.kind == SCHEMA_VALUE_NONE else _number(v, default))


# (Deleted, lane w6-core: `_iterimp_pending`, its last refusal: a DecisionTree* with splitter='random' as the supplied
# estimator. Lane M-TREES makes such a tree BY NAME on the Tree route's second entry with its inner one-tree ExtraTrees
# words (core/meta_admit_boost.mojo module note: AdaBoost and Bagging serve it since lane p3-e0b), so each step's
# fit and predict on the clone's own member runs the inner forest the old Python door ran (`forest_dt_random_inner`).
# The class_weight DICT case was already served (nested-meta AUDIT H: core/member_plan_own.mojo,
# core/member_plan_cw.mojo `member_plan_cw_values`). nf-pb left: parity_b_meta test_iterimp_*.)


def _iterimp_own(clone: MetaNested, mut own: List[Float64]):
    """The supplied estimator's own construction words for the IterativeImputer owner (lane nested-meta P3 a4;
    core/member_plan_own.mojo's one layout): its fit option words and flags, call-stage words and lent array words,
    which the owner's NEW puts back on its plan. Once per construction."""
    member_plan_own_words(clone.plan, clone.aux, own)


def _iterimp_renewed(clone: MetaNested) -> Bool:
    """THE PER-STEP RENEW (lane w35-core): the supplied estimator is a search or a carrier of a search. Lane w37-audit:
    also when the other library made it (core/meta_admit.mojo `_meta_nested_foreign`, a negative owned word; was run as
    cloned, never admitted for a step's rows, labels or splits): then the owner fits that library's clone at every step
    THERE (x_prep/iterimp_run.mojo `iterimp_foreign_step`) instead of admitting it here, the same behaviour as this
    library's search. A few compares, once per construction."""
    if clone.plan.family != MEMBER_FAMILY_ENSEMBLE or len(clone.plan.params) != META_PARAM_COUNT:
        return False
    var foreign = False
    for k in range(len(clone.owned)):  # small-loop(the clone's one owned word)
        if clone.owned[k] < 0:
            foreign = True  # the other library's clone (core/meta_admit.mojo `_meta_nested_foreign`)
    var kind = Int(clone.plan.params[0])
    if kind == META_SEARCH_CLASSIFIER or kind == META_SEARCH_REGRESSOR:
        return foreign or clone.source != 0
    return meta_carrier_renews(clone.plan)


def _admit_iterimp(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                   mut nested: List[MetaNested]) raises -> MemberPlan:
    """The C IterativeImputer's plan (module note): core/meta_iterimp_owner.mojo's entry on this library's Prep route,
    its NEW words from the finals. The supplied estimator is cloned as every carrier clones it (`meta_nested_of_handle`)
    and its six (a meta-estimator) or NEW words (a leaf) are the owner's estimator words; every imputation step's state
    is made from them (x_prep/iterimp_run.mojo `_member_step`: `member_new` on the nested plan, as Bagging's units over
    a nested Pipeline) and refitted on that step's rows.
    THE IMPUTER'S OWN ENTRY (lane w35-core, 2026-12-12; core/meta_iterimp_words.mojo II_OWNER_STORE): when the clone
    owns anything, it is minted as the one nested plan of a plan store entry of its own (`meta_admit_plan`, the tail
    every META kind shares: one body for the adoption, its cleanup and its refusals), which word 1 names and the IMPUTER
    PLAN owns: released with it (core/meta_words.mojo `meta_admit_handle`), deep-copied with it (core/meta_admit.mojo
    `_own_meta_clone`, a holder's `meta_plan_clone`). What it owns:
      * THE NESTED META (lane w33-iterimp; wave33-core-causes.md A, B): a meta-estimator's plan store copy (`owned`);
      * THE NESTED CV SPLITTER (wave33-core-causes.md D, second item; was: no holder, leaked once per construction and
        a candidate's copy named the source's spec): a RidgeCV / LassoCV / ElasticNetCV / LogisticRegressionCV with a
        splitter cv, its minted spec (`specs`), released once, with the entry, and minted again for each copy;
      * THE NESTED META OF THE OTHER LIBRARY (was refused ITERIMP_NESTED_FOREIGN; AGENTS.md part 4 "No release without CPU
        and GPU working"): device='cpu' under a GPU library, or the other numeric_mode: the clone THAT library made
        (`foreign`, pair (0, H)); the owner runs every step on that library's member and route (`seam_meta_iterimp_wrapped`),
        as a carrier runs such a nested meta-estimator, and the save writes the steps through that library;
      * THE NESTED SEARCH (wave33-core-causes.md D; was refused "a search is not taken as the nested estimator ..."): a
        search, or a carrier of a search, its source state (`sources`): admitted AGAIN at every imputation step for that
        step's rows, targets and classes, as scikit-learn clones the estimator per step (word II_OWNER_RENEW: a flag;
        model_selection/meta_admit_search.mojo `meta_iterimp_renew_v1`); the imputer state holds the caller's estimator
        (core/meta_words.mojo `meta_iterimp_renews`).
    The clone handed to `nested` (the record's nested settings and fit-stage checks) owns nothing. Clone, save and load
    make the imputer again by name (the settings hand-over), which admits fresh copies."""
    var words = List[Float64](length=II_OWNER_HEAD, fill=0.0)
    words[II_OWNER_KIND] = Float64(META_ITERIMP)
    words[II_OWNER_FAMILY] = -1.0
    words[II_OWNER_INDEX] = -1.0
    var tail = List[Float64]()
    var own = List[Float64]()  # lane nested-meta P3 a4: the supplied estimator's own words (`_iterimp_own`)
    var kept = List[MetaNested]()  # the supplied estimator's clone, handed to `nested` once the plan is made
    var store = 0  # THE IMPUTER'S OWN ENTRY (doc above), once minted: the refusal below releases it
    var estimator = _given(e, keys, values, String("estimator"))
    if estimator.kind == SCHEMA_VALUE_ESTIMATOR:
        # search_ok / carrier_ok (lane w35-core): THE NESTED SEARCH is admitted again at every step (doc above)
        var clone = meta_nested_of_handle(Int(estimator.integer), 0, True, True)
        if clone.plan.family == MEMBER_FAMILY_ENSEMBLE and Int(clone.plan.params[0]) == META_ITERIMP:
            # an imputer fits and transforms, and an imputation step asks a predict: scikit-learn's parameter check
            var name = clone.name.copy()
            meta_nested_release(clone)
            raise Error("ValueError: The 'estimator' parameter of IterativeImputer must be None or an object implementing "
                        + "'fit' and 'predict'. Got a " + name + " instance instead.")
        if clone.plan.family == MEMBER_FAMILY_ENSEMBLE and (
                len(clone.plan.params) != META_PARAM_COUNT or len(clone.owned) != 1):
            meta_nested_release(clone)
            raise Error("member ABI: IterativeImputer's meta-estimator clone holds its six words and one copy")
        var renews = _iterimp_renewed(clone)
        # lane nested-meta P3 a4 (was refused as META_NESTED_OPTIONS): the leaf's fit option words and flags, its
        # call-stage words and its lent array words go into the owner's words after the bounds (`_iterimp_own`), and
        # the owner's NEW puts them back on its plan (x_prep/meta_iterimp_owner.mojo `_own_words`), so every step's
        # fit and predict hands them (x_prep/iterimp_run.mojo `member_fit_own`, `member_call_staged`)
        _iterimp_own(clone, own)
        words[II_OWNER_FAMILY] = Float64(clone.plan.family)
        words[II_OWNER_NESTED_KIND] = Float64(clone.plan.kind)
        words[II_OWNER_INDEX] = Float64(clone.index)
        words[II_OWNER_MASK] = Float64(clone.mask)
        words[II_OWNER_RENEW] = 1.0 if renews else 0.0
        tail = clone.plan.params.copy()
        var owns = len(clone.owned) > 0 or clone.cv_spec != 0
        kept.append(clone^)
        if owns:
            # THE IMPUTER'S OWN ENTRY: `meta_admit_plan` adopts the clone's copy, spec, foreign clone and source (and
            # releases them itself on a refusal); `kept` then owns nothing
            var holder = meta_admit_plan(META_ITERIMP, 0.0, 0, 0, False, kept, List[Float64](), List[Int](),
                                         List[Float64](), List[List[Int32]](), List[List[Int32]]())
            store = meta_admit_handle(holder)
            words[II_OWNER_STORE] = Float64(store)
    var plan = MemberPlan()
    try:
        plan = _iterimp_plan(e, keys, values, words^, tail, own)
    except error:
        if store != 0:
            meta_plan_release(store)  # with everything it adopted
        for u in range(len(kept)):  # small-loop(the one supplied estimator's clone, on a refusal only)
            meta_nested_release(kept[u])  # what it still owns (nothing once adopted above)
        raise error^
    for u in range(len(kept)):  # small-loop(the one supplied estimator's clone)
        nested.append(kept[u].copy())  # owns nothing (adopted by the entry, or never owned anything)
    return plan^


def _iterimp_plan(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], var words: List[Float64],
                  tail: List[Float64], own: List[Float64]) raises -> MemberPlan:
    """`_admit_iterimp`'s finals after the supplied estimator (moved unchanged out of it by lane w33-iterimp, so a
    refusal here releases the estimator's clone): the owner's NEW words, the initial imputer's route words, the
    estimator's NEW words `tail`, the bounds and the estimator's own words `own`; the plan on the Prep route."""
    # missing_values (`_missing_mark`): None and NaN mark NaN entries, a number marks itself
    var missing = _given(e, keys, values, String("missing_values"))
    var value = nan[DType.float64]()
    if missing.kind != SCHEMA_VALUE_NONE:
        value = _number(missing, nan[DType.float64]())
    if not isnan(value):
        words[II_OWNER_MARK] = 1.0
        words[II_OWNER_MISSING] = value
    words[II_OWNER_POSTERIOR] = 1.0 if _truthy(_given(e, keys, values, String("sample_posterior"))) else 0.0
    var max_iter = _given(e, keys, values, String("max_iter"))
    words[II_OWNER_MAX_ITER] = Float64(Int(max_iter.integer)) if max_iter.kind == SCHEMA_VALUE_INT else 0.0
    words[II_OWNER_TOL] = _number(_given(e, keys, values, String("tol")), 0.0)
    var nnf = _given(e, keys, values, String("n_nearest_features"))
    if nnf.kind == SCHEMA_VALUE_NONE:
        words[II_OWNER_NNF] = -1.0
    else:
        var count = _number(nnf, 1.0)  # a float or a str is refused by its fit stage; read leniently here
        words[II_OWNER_NNF] = Float64(Int(count)) if not (isnan(count) or isinf(count)) else 1.0
    var strategies: List[String] = ["mean", "median", "most_frequent", "constant"]
    var strategy = _code(_given(e, keys, values, String("initial_strategy")), strategies)
    words[II_OWNER_STRATEGY] = Float64(strategy)
    if strategy == IMP_CONSTANT:
        var fill = _given(e, keys, values, String("fill_value"))
        if fill.kind != SCHEMA_VALUE_TEXT:
            words[II_OWNER_FILL] = _number(fill, 0.0)
    var orders: List[String] = ["ascending", "descending", "roman", "arabic", "random"]
    words[II_OWNER_ORDER] = Float64(_code(_given(e, keys, values, String("imputation_order")), orders))
    words[II_OWNER_SKIP] = 1.0 if _truthy(_given(e, keys, values, String("skip_complete"))) else 0.0
    # random_state (`_seed64`): (0 if None else int(value)) modulo 2**64, low and high 32 bits
    var seed = _given(e, keys, values, String("random_state"))
    var integer = Int64(0)
    if seed.kind == SCHEMA_VALUE_INT or seed.kind == SCHEMA_VALUE_BOOL:
        integer = seed.integer
    elif seed.kind == SCHEMA_VALUE_FLOAT or seed.kind == SCHEMA_VALUE_TEXT:
        var number = _number(seed, 0.0)
        integer = Int64(Int(number)) if not (isnan(number) or isinf(number)) else Int64(0)
    var bits = bitcast[DType.uint64](integer)
    words[II_OWNER_SEED_LO] = Float64(Int(bits & 0xFFFFFFFF))
    words[II_OWNER_SEED_HI] = Float64(Int(bits >> 32))
    words[II_OWNER_INDICATOR] = 1.0 if _truthy(_given(e, keys, values, String("add_indicator"))) else 0.0
    words[II_OWNER_KEEP_EMPTY] = 1.0 if _truthy(_given(e, keys, values, String("keep_empty_features"))) else 0.0
    # the initial SimpleImputer's route words on this library (fam2f's SimpleImputer row: word 1 its strategy, then
    # 4 the radix median, 5 the blocked statistics, 9 the R3 work region)
    # (the Prep plan first: the floor's `member_route_words` takes it; fam2f's words do not read it, so the words and
    # the refusal words are those of the former order)
    var prep = member_route(MEMBER_FAMILY_PREP, PREP_KIND_IMPUTER, MEMBER_ROUTE_DEVICE_DEFAULT,
                            MEMBER_ROUTE_MODE_DEFAULT, -1)
    var route_words = List[Float64](length=10, fill=0.0)
    route_words[1] = Float64(strategy)
    member_route_words(MEMBER_FAMILY_PREP, PREP_KIND_IMPUTER, prep, route_words)
    words[II_OWNER_QSELECT] = route_words[4]
    words[II_OWNER_STATS] = route_words[5]
    words[II_OWNER_WORK] = route_words[9]
    words[II_OWNER_REGION] = 1.0 if (prep.route.flags & PREP_ROUTE_OUT) != 0 else 0.0
    words.append(Float64(len(tail)))
    for k in range(len(tail)):  # small-loop(the supplied estimator's NEW words, once per construction)
        words.append(tail[k])
    _bound_words(_given(e, keys, values, String("min_value")), -inf[DType.float64](), words)
    _bound_words(_given(e, keys, values, String("max_value")), inf[DType.float64](), words)
    for k in range(len(own)):  # small-loop(the supplied estimator's own words, once per construction)
        words.append(own[k])
    var plan = MemberPlan()
    plan.family = MEMBER_FAMILY_ENSEMBLE
    plan.kind = META_ITERIMP
    plan.route = prep.route
    plan.member = MemberRef(EntryRef(seam_meta_iterimp_owner(), 0), II_OWNER_CAPABILITIES, prep.member.work)
    plan.params = words^
    return plan^
