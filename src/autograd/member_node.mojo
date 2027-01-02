# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN ESTIMATOR AS A NODE OF A SESSION AND OF A CAPTURED PROGRAM (lane w887, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md
part (f); Andrew: "Someone should ultimately be able to combine filtering, PCA, clustering, neural networks, regression
and statistical analysis in a single computational workflow"). It is the FUNCTION NODE of autograd/function_node.mojo
with a member of an estimator as its target: the same operation code, the same words (a path and its arguments' JSON
text), the same plan, record, lending of inputs, outputs, report, saved form and derivative rules. This module holds only
what a member's call has that a function's has not: a STATE.

THE FOUR NODES. The path names a class, or a member of it; the reserved arguments say which node it is:

  "PCA"             {"@new": {"n_components": 3}}                    the estimator made, unfitted. An argument that is an
                                                                    estimator is {"@make": "<Class>", its arguments}, a list
                                                                    of them [{"@make": ..}, ..], named ones [["name",
                                                                    {"@make": ..}], ..]
  "PCA.fit"         {"@state": {"@input": 0}, "X": {"@input": 1}}   a method: X, y and sample_weight the call's own inputs,
                                                                    every other array under its name, every other value a
                                                                    keyword of the method
  "PCA.components_" {"@state": {"@input": 0}}                        a fitted attribute, as the class presents it
  "PCA"             {"@state": [n, w0, w1, ...]}                     a SAVED state: the n bytes the library saves for it, eight
                                                                    a whole number (Session.function_value of a state
                                                                    answers these words), so a saved program carries it

  "PCA.transform"   {"@state": {"@make": "PCA", ..}, "X": {"@input": 0}}  lane w998: a method called on an object of the
                                                                    CALLER'S OWN (one made or loaded outside the session: a
                                                                    loaded program, "Program.run"), in the forms of AN
                                                                    ESTIMATOR GIVEN AS A VALUE below. The node's plan makes
                                                                    it once and holds it for the session's life; each call
                                                                    runs on it, and it is no input of the node.
  "PCA.fit"         {"@state": {"@make": "PCA", "@own": h}, "X": ..}  lane w1009: a method that CHANGES its object (fit,
                                                                    partial_fit, step), called on an object of the
                                                                    caller's own: THE OBJECT ITSELF, by its handle h
                                                                    (THE CALLER'S OWN OBJECT, below)

THE CALLER'S OWN OBJECT (lane w1009; before, lane w998a refused a method that changes it). In the reference a method that
changes its object changes THE object the caller holds: after `pca.fit(X)` the caller's pca is fitted. Whether a node may
hold the caller's object itself is decided by the C interface's ownership rules (capi/mojolearn_core.h OWNERSHIP AND
LIFETIME), and it may:
  - a state is an opaque handle the CORE owns in its state table until mojolearn_member_free, which its owner calls
    exactly once: so the node names the handle and frees nothing (the plan does not list it among the objects it made,
    and the record that holds it is not its owner: `MemberHeld.borrowed`, which a later method's record inherits);
  - a handle that was freed is refused in words by the table's generation check at every use, never a dangling pointer:
    so a node that outlives the caller's object (a later call of the same node, a replay of a captured program) is
    refused in words, and nothing is read from freed memory. No hold is taken on the object: a hold would keep a
    freed object's words alive for calls that are refused anyway;
  - a handle names an object of ONE process: in another process the same number may name another live object, of the
    same class even, which the generation check cannot tell. So no file ever holds one: a save writes the object's
    state as it is then, by value, and a load gives the loaded program an object of its own made from it, whose
    handle the loaded node names (lane w1098, autograd/program_states.mojo; before, the save was refused in words);
  - a state is used from one thread at a time: the session's call on it is the caller's own call, on its thread.
So the method runs on the caller's state IN PLACE (no copy is made by a save and a load: `member_held_plan` gives it as
it is, not as the session's one copy), the caller's object is fitted when the node has run, and the node answers, as
every method that changes its state does, the output "state": a tensor of the session that stands for the SAME object,
for the later nodes of the graph. A method that changes nothing still goes by the object's description (its settings,
or its saved words), which a saved program carries; the handle form is written by the binder for a changing method
alone (autograd/function_bind.mojo `_put_taken`). A description given with a changing method (a C caller's own
{"@state": {"@make": ..}} without "@own") is refused in words, as before: a copy would leave the caller's object as
it was.

A STATE A FUNCTION ANSWERS (lane w998: import_model's program, importers.onnx.read's graph, check_cv's splitter) is a state of
the session like the ones above: the function node's record owns it (`member_function_states`), its tensor is named as a later
node's "@state", and it is freed with the graph. One the function was given and answered back is borrowed, never freed here.

AN ESTIMATOR GIVEN AS A VALUE, to another or to a function (`member_value`), goes AS IT IS, its fit with it (lane w907a:
FrozenEstimator, a conformal wrapper's prefit=True, inspection.permutation_importance on a fitted model), in one of three forms:

  {"@make": "Ridge", "alpha": 2.0}                                  one that is not fitted: its settings
  {"@make": "Ridge", "@state": [n, w0, w1, ...]}                    a fitted one of the caller's own, by its saved words, loaded
                                                                    once per node per session (`member_fitted_text`); so too a
                                                                    Program, a layer with its weights, a loaded model
  {"@make": "Ridge", "@state": {"@rebuilt": h}}                     the same of a program read from a file: the state the
                                                                    session rebuilt once for all the nodes that name it
                                                                    (lane w1098, autograd/program_states.mojo)
  {"@state": {"@input": 2}}                                         one that a node of the session answered: input 2's state at
                                                                    each call, no copy, so a program that fits it runs on
                                                                    this run's fit (`MemberLent`)
Whether the other one clones it, fits it again or uses its fit is the library's to say, as for the single call.

A SETTING THAT IS A TENSOR (lane w1097; before, refused): "VariogramModel" {"@new": {"psill": {"@value": 0}, "range": 2.0}}.
Its numbers are the setting at each call: one element a number, a line of them a list (autograd/function_args.mojo
`fn_view_setting`). The state then depends on the tensors that require a gradient as a fitted one does on its data
(MEMBER_FIT_SETTINGS, each by its name), a fit of it included: a rule that knows what a setting does to the answer gives its
gradient (VariogramModel, geostat/rules_variogram.mojo), and a backward that needs any other is refused by name, never
answered as zero. A kernel object's free numbers go as its theta: K = kernel.clone_with_theta(theta)(X).

THE STATE IS A VALUE OF THE SESSION. A node that makes or changes a state answers, last, the output "state": a tensor of
one int32 word (always 1, so nothing of a handle, an address or a run enters a value) whose RECORD owns the library's
state. A later node names that tensor as its "@state". A METHOD THAT CHANGES THE STATE (the schema says which:
MOJOLEARN_INPUT_CHANGES_STATE of the method's words: a fit, a method that returns the estimator, load_state_dict, train_step,
an optimizer's step, a stream's draws) TAKES IT OVER, as the class's own method changes its object: its answer "state" is the
one to name from there on, and the older tensor is refused in words. So a chain of fit and transform costs one
construction, one fit and one transform, no copy of a state and no second construction. The states of a graph are freed
with its records (Session.reset, the next run of a program, the session's close); a saved state is loaded once per node
and session and freed with the session, and a method that would change it works on a state loaded for that call. A saved
layer whose training forward moves what it holds (BatchNorm1d, BatchNorm2d, Dropout2d, BasicBlock) is copied for each run
of its node, so every run of a program starts from what was saved (lane w941).

AN ANSWER OF TEXTS (lane w907: feature_names_in_, get_feature_names_out, the labels of a fit on texts) is no tensor's value:
the node answers beside it the number of its texts, the output "<name>.@texts", whose tensor stands for them
(`member_texts_marked`; Session.function_value answers the texts). A table given for y or for a further array is the matrix of its
columns (`_table_numbers`); X stays a table, its columns' names with it.

THE CALL IS THE SINGLE CALL. mojolearn_estimator_new_named, mojolearn_member_call_named, mojolearn_estimator_present
(core/verify_c.mojo: the entries every adapter calls), with X, y and the weights as described arrays (the form an adapter
gives them in): the class's admission, refusals, route, kernels and bits. The operation, its flags and what it answers
are asked ONCE, when the node is planned (`member_plan_read`).

COST. Per call beyond the single call: the lent arrays' descriptors, and for a node that answers a state one word of
four bytes. Per state made: one question where it runs. A function node pays one compare. No loop over data anywhere but
`_named_array`, which builds the value form the C entry itself reads (a forecaster's regressors, partial_fit's classes).
Serial by nature: one node is one call; the estimator's own work is parallel inside. State: none here (the session's
`FnNodes` holds the records). Unsafe memory operations: none but the addresses the C entry takes."""
from std.memory import bitcast
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_NULL, JSON_NUMBER, JSON_OBJECT, JSON_STRING, json_parse, json_kind, json_count, json_item,
    json_member, json_number_int, json_string, json_string_is,
)
from core.json_schema_value import json_call_value, json_integer_token
from core.c_array_block import CArrayBlock, C_LAYOUT_SPARSE
from core.fn_entry_kit import fn_lent
from core.abi.abi_core import MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_NAMES, MEMBER_OP_INVERSE_TRANSFORM
from core.member_convert import member_convert
from core.abi.abi_core import MEMBER_OP_PREDICT  # lane w1132d: `_method`
from core.member_families import MEMBER_FAMILY_FORECAST, MEMBER_FAMILY_FORECAST_SEQ, MEMBER_FAMILY_FORECAST_X
from core.member_families import MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_XNEIGHBORS  # lane w1179: `_method`
from core.member_families import MEMBER_FAMILY_GEOSTAT, MEMBER_FAMILY_SIGNAL  # lane w1178: `_method`
from core.member_families import MEMBER_FAMILY_COPULA, MEMBER_FAMILY_DENSITY, MEMBER_FAMILY_MIXTURE  # lane w1332: `_method`
from core.member_families import MEMBER_FAMILY_BAYES  # lane w1395: `_method`
from core.abi.abi_core import MEMBER_OP_TRANSFORM  # the same
from core.member_families import MEMBER_FAMILY_NLME, MEMBER_FAMILY_SEQUENCE  # lane w1106i: `member_call`
from core.device_array_rule import member_array_lent_method  # lane w1143: `member_call`, `member_reads_device`
from core.member_dtypes import MEMBER_F16, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, member_dtype_bytes
from core.member_schema_types import (
    SCHEMA_OUTPUT_RESULT, SCHEMA_ROLE_CLASS_CODES,
    SchemaValue, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_INPUT_CLASSES,
    SCHEMA_INPUT_EXOG, SCHEMA_INPUT_LENGTHS, SCHEMA_INPUT_X, SCHEMA_INPUT_Y, SCHEMA_OUTPUT_SELF, SCHEMA_OUTPUT_SCALAR,
    SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SCHEMA_HANDLE_DROP, SCHEMA_HANDLE_PASSTHROUGH, SCHEMA_INPUT_CHANGES_STATE,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_BOOL, SCHEMA_INPUT_CHANGES_STATE_WHEN,
)
from core.member_state_entry import member_state_find
from core.result_array import ResultArray, RESULT_DTYPE_TEXT, RESULT_NOTICES
from core.saved_parts import member_saves_whole  # lane w1098a: a state whose settings are not the whole of it
from core.result_store import result_at, FunctionResultPtr
from core.verify_c import (
    verify_c_new, verify_c_free, verify_c_present, verify_c_call_noticed, verify_c_notices, verify_c_method,
    verify_c_method_output, verify_c_state_on_gpu, verify_c_param_value, verify_c_saved_bytes, verify_c_loaded,
    verify_c_result_free, verify_c_member_reads, verify_c_state_class, verify_c_member_signature,
)
from core.device_array_rule import DEVICE_ARRAY_OWN
from autograd.function_args import (
    FnArgs, FN_ARG_TABLE, FN_INPUT_MARK, FN_LAYOUT_TABLE, FN_MAKE_MARK, FN_NEW_MARK, FN_STATE_MARK, fn_array_marker,
    fn_array_argument, fn_state_argument, fn_state_held, fn_value_marker, fn_value_argument,  # lane w1097: the last two
)
from autograd.function_args import FN_OWN_MARK  # lane w1009: the caller's own object itself
from autograd.function_args import FN_REBUILT_MARK  # lane w1098: a state rebuilt from a program file
from autograd.member_rule_marks import member_all_over, member_text_values, member_whole_values  # lane w1106h
# lane w1110: what a rule is bound with that a KERNEL's state alone shows (its construction as text, its held numbers) is
# the kernels' family's to answer: asked through the rule door (`member_rule_values`), where lane w899's and lane w1106h's
# modules (kernel_methods/kernel_text.mojo, kernel_held.mojo) were imported here
from autograd.rule_door import (
    RuleAsk, RULE_OP_STATE, RULE_STATE_KERNEL, RULE_STATE_KERNEL_LIST, RULE_STATE_KERNEL_HELD, rule_door_call,
)
from autograd.nn_cbw import _fnv
from autograd.tape import Tensor

#: what a node's target is (MemberTarget.kind): a function; an estimator made; a saved state; a method; an attribute
comptime MEMBER_NONE = 0
comptime MEMBER_NEW = 1
comptime MEMBER_SAVED = 2
comptime MEMBER_METHOD = 3
comptime MEMBER_ATTRIBUTE = 4

#: the output that is the state
comptime MEMBER_STATE_OUTPUT = "state"
#: the part of a text output that a tensor stands for (`member_texts_marked`)
comptime MEMBER_TEXTS_OUTPUT = "@texts"

#: the kinds of a visible output (autograd/function_node.mojo FN_KIND_*, restated: that module imports this one)
comptime _KIND_SCALAR = 0
comptime _KIND_ARRAY = 1
comptime _KIND_STATE = 3

#: capi/mojolearn_core.h MOJOLEARN_LAYOUT_STRIDED, the descriptor's words and MOJOLEARN_CALL_NOTICES (a call answers
#: MOJOLEARN_NOTICED when it left a warning)
comptime _STRIDED = 2048
comptime _STRIDED_WORDS = 22
comptime _CALL_NOTICES = 2305843009213693952
#: capi/capi_abi.mojo CAPI_CALL_ANSWERS_THERE (restated, as the words above): an answer that stays on the device
comptime _CALL_ANSWERS_THERE = 288230376151711744
#: the first dtype word that says how an array is described (core/member_host_door.mojo MEMBER_LAYOUT_*), not its elements
comptime _LAYOUTS = 256


#: the handle a lent state's value holds until a call fills it: this and the number of its input (`member_lent_places`)
comptime _LENT_FIRST = -4611686018427387904
#: core/member_param_tree.mojo SCHEMA_VALUE_TREE, restated as autograd/function_bind.mojo does
comptime _VALUE_TREE = 16
#: X's column names among a call's own values (capi: the reserved keyword of a fit and of every call on X)
comptime MEMBER_FEATURE_NAMES = "feature_names_in"


struct MemberLent(ImplicitlyCopyable, Movable):
    """Where one call's values hold an estimator the session lends it, {"@state": {"@input": i}} (module note): value
    `value` of the node's, its handle `at` (or, `inside` a nested value, the exact word `at`), and the input `input`."""
    var value: Int
    var at: Int
    var inside: Bool
    var input: Int

    def __init__(out self, value: Int, at: Int, inside: Bool, input: Int):
        self.value = value
        self.at = at
        self.inside = inside
        self.input = input


struct MemberTarget(Copyable, Movable):
    """What a node of an estimator calls, resolved once when the node is planned. Of a function's node (kind MEMBER_NONE) `lent`
    alone is read."""
    var kind: Int
    var class_name: String
    var member: String
    #: the method's operation, its flags word (its fit output, or its query + 1), and which of its arrays the C entry
    #: takes as named values (MOJOLEARN_INPUT_CLASSES, _EXOG, _LENGTHS bits)
    var op: Int
    var flags: Int
    var inputs: Int
    #: the method's outputs that are new states (a kernel's clone_with_theta): their numbers and names
    var made: List[Int]
    var made_names: List[String]
    #: the method changes its state, and takes it over; and it fits it anew (a partial_fit does not)
    var changes: Bool
    var fits: Bool
    #: lane w1439 (the schema's "changes_state_when", MOJOLEARN_INPUT_CHANGES_STATE_WHEN): the method changes its state
    #: under one setting of the state alone: the setting's name ("" for every other method) and the values of it that
    #: leave the state as it was, as texts (`_setting_text`). Read once, at the node's build; where the node's state is
    #: known then (an object of the caller's own), `changes` is decided from the state's own setting there
    var when_param: String
    var when_not_in: List[String]
    #: lane w1446 (audit w1445, F2 and F4): the setting is asked when the call RUNS: the node's plan answers no changed
    #: state and the state's setting may say otherwise then (a state of the graph, or an object of the caller's own, whose
    #: setting the caller may have changed since the plan was made). Decided once, at the build; False for every other method
    var asks_setting: Bool
    #: the method takes X and y in its array block (Sequential.loss_and_grads), not as the call's own (lane w914's needs)
    var in_block: Bool
    #: a network layer's method: what it has to do with the values a layer's backward reads (autograd/rule_door.mojo
    #: RULE_NET_*; 0 for every other)
    var net: Int
    #: a saved state whose forward moves what the layer holds (sequence/rules_layers.mojo `member_net_moves`): each call of its
    #: node, so each run of a program, has a copy of its own (lane w941)
    var moves: Bool
    #: the estimators of the session among the values: the named values', or, of a construction, the settings'
    var lent: List[MemberLent]
    #: the answer may be texts (the labels of a fit on texts, get_feature_names_out): `member_texts_marked` looks for them
    var texts: Bool
    #: the construction's named values ("@new")
    var new_keys: List[String]
    var new_values: List[SchemaValue]
    #: the class's name as one word (a state is compared by it: no text at a call); of a named constructor (make_pipeline)
    #: the class it makes
    var class_word: Int
    #: a saved state: the state loaded from its words, the session's
    var family: Int
    var state: Int
    var on_gpu: Bool
    #: lane w1009: `state` is an object of the caller's own ITSELF (module note THE CALLER'S OWN OBJECT): the plan did
    #: not make it and never frees it, and the method runs on it in place
    var borrowed: Bool
    #: lane w1100 (audit w1100a): the construction parameters a rule THROUGH this class's fit reads beside the method's own
    #: (glm/rules_implicit_fit.mojo `implicit_fit_params`), found once per node per session, at its first recorded
    #: call whose state was fitted on a tensor that requires a gradient (`fit_keys_read`); none for most classes
    var fit_keys: List[String]
    var fit_keys_read: Bool
    #: the construction parameters the derivative rule reads, and THIS call's values of them, with a word that tells two
    #: sets of values apart (autograd/function_rules.mojo `member_rule_word`; set when a recorded call binds its rule)
    var rule_keys: List[String]
    var rule_values: List[SchemaValue]
    var rule_word: Int
    #: audit w1097a: of a kernel cloned with a theta, THIS call's text of it (autograd/ops_api.mojo `_member_theta_values`)
    var theta_text: String

    def __init__(out self):
        self.kind = MEMBER_NONE
        self.class_name = String("")
        self.member = String("")
        self.op = 0
        self.flags = 0
        self.inputs = 0
        self.made = List[Int]()
        self.made_names = List[String]()
        self.changes = False
        self.fits = False
        self.when_param = String("")
        self.when_not_in = List[String]()
        self.asks_setting = False
        self.in_block = False
        self.net = 0
        self.moves = False
        self.lent = List[MemberLent]()
        self.texts = False
        self.new_keys = List[String]()
        self.new_values = List[SchemaValue]()
        self.class_word = 0
        self.family = 0
        self.state = 0
        self.on_gpu = False
        self.borrowed = False
        self.fit_keys = List[String]()
        self.fit_keys_read = False
        self.rule_keys = List[String]()
        self.rule_values = List[SchemaValue]()
        self.rule_word = 0
        self.theta_text = String("")


struct MemberAnswered(Copyable, Movable):
    """A state the library answered (best_estimator_, one of estimators_, a step of named_steps): a copy of its own, owned
    by the record of the call that answered it. `output` the node's visible output, `name` its entry's name, `item` its
    place in a list (-1: the output is one state), `entry` its place in the record's outputs."""
    var family: Int
    var state: Int
    var class_word: Int
    var on_gpu: Bool
    var moved: Bool
    var output: Int
    var item: Int
    var entry: Int
    var name: String
    #: lane w998: the state is the one the call was GIVEN and answered back (check_cv given a splitter: the RESULT's
    #: "@given.<output>"): another owner frees it (the node's plan, or the record that lent it), never this record
    var borrowed: Bool

    def __init__(out self, family: Int, state: Int, output: Int, item: Int, var name: String):
        self.borrowed = False
        self.family = family
        self.state = state
        self.class_word = 0
        self.on_gpu = False
        self.moved = False
        self.output = output
        self.item = item
        self.entry = -1
        self.name = name^


struct MemberHeld(Copyable, Movable):
    """The state one call ran on, in the call's record: the library's state, its class's word, whether this record owns it
    (it then frees it) or a later call took it over, whether it is the session's one copy of a saved state, where it runs,
    the warnings the call left, and, for a state fitted on tensors that require a gradient, those tensors: a later call on
    it depends on them."""
    var family: Int
    var state: Int
    var class_word: Int
    var owned: Bool
    var moved: Bool
    var shared: Bool
    var on_gpu: Bool
    #: lane w1009: the state is an object of the caller's own itself (module note THE CALLER'S OWN OBJECT): no record
    #: ever owns it, whichever method changed it last
    var borrowed: Bool
    #: lane w1132d: the session keeps device answers (autograd/function_lend.mojo `fn_lends`), said by it before the call
    var answers_there: Bool
    #: the entry of the record's outputs that is the state (-1: this call answers none)
    var entry: Int
    #: the record whose state this call was given (-1: none, or a state made for this call), and which of the states
    #: that record's call answered (-1: the state it holds)
    var source: Int
    var part: Int
    #: the states the call answered beside its own (`MemberAnswered`)
    var answered: List[MemberAnswered]
    var texts: List[String]
    var categories: List[Int]
    var fitted_on: List[Tensor]
    #: lane w1100: which of those tensors hold integer words (a classifier's labels: no gradient is asked of them, and a
    #: rule through the fit reads them as its inputs do): bit j for tensor j of `fitted_on` (`member_fitted_label`). One
    #: word, so nothing is allocated or kept in step beside the list (audit w1100a: a list of Bool was, one a record, and
    #: every append to `fitted_on` had to be paired with one to it); 0 wherever `fitted_on` is cleared, copied with it
    var fitted_labels: Int
    #: what those tensors are (autograd/rule_door.mojo RULE_FIT_*): the fit's X, its X and y, its X, y and
    #: sample_weight, the settings the state was made with (and, audit w1100a, those with a fit's data behind them), or
    #: anything else
    var fitted_as: Int
    #: lane w1097, of settings (MEMBER_FIT_SETTINGS) alone: the name of each, in `fitted_on`'s order ("psill"; "theta" for a
    #: kernel that clone_with_theta answered)
    var fitted_names: List[String]
    #: of a fit whose every tensor is kept by its name (autograd/rule_door.mojo RULE_FIT_NAMED) alone: the arguments' names, in
    #: `fitted_on`'s order, and the fit's other values. Empty lists, which hold nothing, for every other state
    var fitted_inputs: List[String]
    var fitted_keys: List[String]
    var fitted_values: List[SchemaValue]
    #: the state was made with a fitted estimator of the session among its settings (a FrozenEstimator): a fit of its own does
    #: not end its dependence on the tensors that one was fitted on
    var keeps_fits: Bool
    #: the host words a device session downloaded for this call that the state reads again after it (a network layer keeps its
    #: input's ADDRESS for its backward): the record owns them for the life of the graph, and frees them with it
    var words: List[List[Float32]]
    #: the state's construction parameters read so far (a rule's: `member_rule_values`)
    var param_keys: List[String]
    var param_values: List[SchemaValue]

    def __init__(out self):
        self.family = 0
        self.state = 0
        self.class_word = 0
        self.owned = False
        self.moved = False
        self.shared = False
        self.on_gpu = False
        self.borrowed = False
        self.answers_there = False
        self.entry = -1
        self.source = -1
        self.part = -1
        self.answered = List[MemberAnswered]()
        self.texts = List[String]()
        self.categories = List[Int]()
        self.fitted_on = List[Tensor]()
        self.fitted_labels = 0
        self.fitted_as = 0
        self.fitted_names = List[String]()
        self.fitted_inputs = List[String]()
        self.fitted_keys = List[String]()
        self.fitted_values = List[SchemaValue]()
        self.keeps_fits = False
        self.words = List[List[Float32]]()
        self.param_keys = List[String]()
        self.param_values = List[SchemaValue]()

    def place(self, entry: Int) -> Int:
        """Which state output `entry` of the record is: -1 the state the call holds, k answered state k; -2 none."""
        if entry >= 0 and self.entry == entry:
            return -1
        for k in range(len(self.answered)):  # small-loop(the states one attribute answered)
            if self.answered[k].entry == entry:
                return k
        return -2


def member_fitted_label(labels: Int, j: Int) -> Bool:
    """Whether tensor j of a state's `fitted_on` holds integer words (`MemberHeld.fitted_labels`; lane w1100). A state
    that depends on more than 62 tensors names none of the later ones as labels (a fit is given three)."""
    return j < 62 and ((labels >> j) & 1) != 0


def member_held_plan(target: MemberTarget, mut held: MemberHeld):
    """Lane w998: the state a method node's plan holds (`member_plan_read`: an object of the caller's own) as the state this
    call runs on: the session's one copy, as a saved state's is (`member_call`), or (lane w1009, `target.borrowed`) the
    caller's object ITSELF, which a method that changes it changes in place and which no record owns. Six words a call
    of such a node."""
    held.family = target.family
    held.state = target.state
    held.class_word = target.class_word
    held.on_gpu = target.on_gpu
    held.shared = not target.borrowed
    held.borrowed = target.borrowed


def member_changes_object(path: String) -> Bool:
    """Lane w1009: whether `path` ("PCA.fit") names a METHOD that changes the object it is called on (the schema's
    word, MOJOLEARN_INPUT_CHANGES_STATE of the method's words: `member_plan_read` reads the same). False for a class, an
    attribute and a name the library does not know (each is refused, or served, by the node's own reading). One
    question of the front, by the binder, per call made on an object of the caller's own."""
    var dot = path.rfind(".")
    if dot <= 0:
        return False
    try:
        var words = verify_c_method(String(path[byte=:dot]), String(path[byte=dot + 1:]))
        return (words[2] & SCHEMA_INPUT_CHANGES_STATE) != 0
    except:
        return False


def member_own_text(state: Int) raises -> String:
    """Lane w1009: an estimator of the caller's own as the node of a method that CHANGES it holds it: the object itself,
    {"@make": "<Class>", "@own": h}, h its handle (module note THE CALLER'S OWN OBJECT). The class is the table's word
    for the state; a handle that is not live is refused here in the table's words."""
    var entry = member_state_find(state)
    return ("{\"" + String(FN_MAKE_MARK) + "\": \"" + entry[].record.name + "\", \"" + String(FN_OWN_MARK) + "\": "
            + String(state) + "}")


def _own_state(doc: JsonDoc, given: Int, who: String, class_name: String, mut family: Int) raises -> Int:
    """Lane w1009: the caller's own object that {"@make": "<Class>", "@own": h} names: its handle, checked live by the
    state table, and its family into `family` (the caller compares its class). A handle the table no longer holds (the
    caller freed the object; or the node's words came from another process, in a saved program) is refused in words
    that say what happened and what to do."""
    var mark = json_member(doc, given, FN_OWN_MARK)
    if json_kind(doc, mark) != JSON_NUMBER or not json_integer_token(doc.text[mark]):
        raise Error("TypeError: Session.function: " + who + ": \"@own\" is the handle of an estimator of the caller's own")
    var state = json_number_int(doc, mark)
    try:
        var entry = member_state_find(state)
        family = entry[].family
    except:
        raise Error("ValueError: Session.function: " + who + ": the " + class_name + " this call is made on no longer "
            + "exists. A method that changes an estimator made outside the session changes that object itself, so the "
            + "node holds the object, not a copy: it cannot run after the object was freed. Save the program while the "
            + "object lives (Program.save writes its state into the file), or make the " + class_name + " in the "
            + "session to keep it with the graph (the node \"" + class_name + "\")")
    return state


def member_release(mut held: MemberHeld):
    """Free the states a record owns, each once. Never raises."""
    for k in range(len(held.answered)):  # small-loop(the states one attribute answered: none for most calls)
        if held.answered[k].state != 0 and not held.answered[k].borrowed:
            try:
                verify_c_free(held.answered[k].family, held.answered[k].state)
            except:
                pass
    held.answered.clear()
    if held.owned and held.state != 0:
        try:
            verify_c_free(held.family, held.state)
        except:
            pass
    held.state = 0
    held.owned = False
    held.fitted_on.clear()
    held.fitted_labels = 0
    held.words.clear()


# ------------------------------------------------------------------ the arguments


def _lent_input(doc: JsonDoc, node: Int) raises -> Int:
    """The input that {"@state": {"@input": i}}, an estimator of the session given as a value, names; -1 for any other
    value."""
    if json_kind(doc, node) != JSON_OBJECT or json_count(doc, node) != 1:
        return -1
    var mark = json_member(doc, json_member(doc, node, FN_STATE_MARK), FN_INPUT_MARK)
    if mark < 0 or json_kind(doc, mark) != JSON_NUMBER or not json_integer_token(doc.text[mark]):
        return -1
    return json_number_int(doc, mark)


def _is_estimator(doc: JsonDoc, node: Int) raises -> Bool:
    """Whether a value is an estimator in one of the forms of the module note."""
    return json_member(doc, node, FN_MAKE_MARK) >= 0 or _lent_input(doc, node) >= 0


def member_lent_places(values: List[SchemaValue], mut used: List[Int], mut lent: List[MemberLent]):
    """Where `values`, as `member_value` made them, hold an estimator the session lends, into `lent`, and their inputs into
    `used` (every input is named by some argument: autograd/function_node.mojo `_plan_inputs`). One pass over the values'
    handles and nested nodes, once per node per session."""
    for k in range(len(values)):  # small-loop(the node's named values)
        for h in range(len(values[k].handles)):  # small-loop(one value's estimators)
            var which = _lent_number(Int(values[k].handles[h]))
            if which >= 0:
                lent.append(MemberLent(k, h, False, which))
                used.append(which)
        if values[k].kind != _VALUE_TREE:
            continue
        for j in range(len(values[k].numbers)):  # small-loop(one nested value's nodes)
            if (Int(values[k].exact[2 * j]) & 255) != SCHEMA_VALUE_ESTIMATOR:
                continue
            var which = _lent_number(Int(values[k].exact[2 * j + 1]))
            if which >= 0:
                lent.append(MemberLent(k, 2 * j + 1, True, which))
                used.append(which)


def _lent_number(handle: Int) -> Int:
    """The input a value's handle stands for until a call fills it, -1 for a state's own handle and a step's word."""
    return handle - _LENT_FIRST if handle < SCHEMA_HANDLE_PASSTHROUGH else -1


def member_lent_put(mut values: List[SchemaValue], at: MemberLent, state: Int):
    """The library's state `state` in the place `at` of one call's values."""
    if at.inside:
        values[at.value].exact[at.at] = Int64(state)
        return
    values[at.value].handles[at.at] = Int64(state)
    if values[at.value].kind == SCHEMA_VALUE_ESTIMATOR:
        values[at.value].integer = Int64(state)


struct MemberTexts(Movable):
    """The saved forms of the caller's own estimators that a session gave as values: by the state's handle, the words it was
    saved to and those words as a node's text. A session's own (`FnNodes.saved_texts`): an estimator given to many calls is
    written as text once per value it has. THE HANDLE ALONE DOES NOT SAY THE VALUE: a fit, set_params, a layer's step or a
    stream's draw changes the state behind it, and nothing counts those writes, so each call saves the state and its words
    are compared with the ones kept; other words are written again. A freed estimator's are dropped when another one's come."""
    var states: List[Int]
    var words: List[List[UInt8]]
    var texts: List[String]

    def __init__(out self):
        self.states = List[Int]()
        self.words = List[List[UInt8]]()
        self.texts = List[String]()

    def text_of(mut self, state: Int, var field: ResultArray) -> String:
        """The words `field` that `state` was just saved to, as text: the kept one when the state is as it was."""
        for k in range(len(self.states)):  # small-loop(the caller's estimators this session was given)
            if self.states[k] != state:
                continue
            if not _same_words(self.words[k], field.data):
                self.texts[k] = _words_text(field)
                swap(self.words[k], field.data)
            return self.texts[k].copy()
        self._drop_freed()
        var text = _words_text(field)
        var words = List[UInt8]()
        swap(words, field.data)
        self.states.append(state)
        self.words.append(words^)
        self.texts.append(text.copy())
        return text^

    def _drop_freed(mut self):
        """The entries of the estimators the caller has freed, gone. Once per estimator the session had not met."""
        for k in range(len(self.states) - 1, -1, -1):  # small-loop(as above)
            try:
                _ = member_state_find(self.states[k])
            except:
                _ = self.states.pop(k)
                _ = self.words.pop(k)
                _ = self.texts.pop(k)


def _same_words(a: List[UInt8], b: List[UInt8]) -> Bool:
    """Whether two saved states are the same bytes: one compare a byte, where the text of them is three characters a byte."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # native data loop (one saved state's bytes, beside the save that wrote them)
        if a[i] != b[i]:
            return False
    return True


def member_fitted_text(state: Int, mut kept: MemberTexts) raises -> String:
    """The saved words of the caller's own estimator `state` as a node's text holds them, "[n, w0, w1, ..]"; "" for one that
    is not fitted, which goes by its settings. A fitted one whose state the library does not save is REFUSED in words that
    name its class and carry the save's own reason (lane w927: before, it went by its settings without a word, an unfitted
    stand-in for a fitted model, which is a wrong answer). Once per estimator given per call the caller writes (one save; the
    text of the words once per value the estimator has, `kept`); nothing at a replay. Lane w1098a: A STATE NO FIT MADE
    (core/saved_parts.mojo `member_saves_whole`: a Program, a layer or a block with its weights, a model that was loaded, a
    random stream at its position) goes by its saved words too: its settings made another one, a layer with weights of its
    own draw, and a Program has none to be made from."""
    var entry = member_state_find(state)
    if not entry[].record.fitted and not member_saves_whole(entry[].family):
        return String("")
    try:
        return kept.text_of(state, member_state_words(entry[].family, state))
    except error:
        raise Error("ValueError: Session.function: the " + entry[].record.name + " given as a value has no saved form to go "
            + "into the session as it is (" + String(error) + "); make it, and fit it, in the session")


def _words_text(field: ResultArray) -> String:
    """A saved state's words as a list of whole numbers."""
    var count = field.count()
    var words = fn_lent[DType.int64](Int(field.data.unsafe_ptr()), count)
    var text = String("[")
    for k in range(count):  # small-loop(one saved state's words, eight bytes each)
        text += (", " if k > 0 else "") + String(Int(words[k]))
    _ = len(field.data)  # read through its address above (AGENTS.md part 6)
    return text + "]"


def _names_given(who: String, doc: JsonDoc, node: Int) raises -> List[String]:
    """X's column names given by name ("feature_names_in": a list of texts, or None: X's columns have none)."""
    var names = List[String]()
    if json_kind(doc, node) == JSON_NULL:
        return names^
    var single = json_kind(doc, node) == JSON_STRING
    if not single and json_kind(doc, node) != JSON_ARRAY:
        raise Error("TypeError: Session.function: " + who + ": feature_names_in is the list of X's column names")
    for i in range(1 if single else json_count(doc, node)):  # small-loop(X's columns, once per node per session)
        var item = node if single else json_item(doc, node, i)
        if json_kind(doc, item) != JSON_STRING:
            raise Error("TypeError: Session.function: " + who + ": feature_names_in is the list of X's column names")
        names.append(json_string(doc, item))
    return names^


def _step_pairs(doc: JsonDoc, node: Int) raises -> Bool:
    """Whether a list holds [name, step] pairs alone, a step an estimator, "drop" or "passthrough" (Pipeline's steps)."""
    for i in range(json_count(doc, node)):  # small-loop(the listed steps)
        var item = json_item(doc, node, i)
        if (json_kind(doc, item) != JSON_ARRAY or json_count(doc, item) != 2
                or json_kind(doc, json_item(doc, item, 0)) != JSON_STRING):
            return False
        var step = json_item(doc, item, 1)
        if (not _is_estimator(doc, step) and not json_string_is(doc, step, "drop")
                and not json_string_is(doc, step, "passthrough")):
            return False
    return True


def _estimators_and_words(doc: JsonDoc, node: Int) raises -> Bool:
    """Whether a list holds estimators and, among them, the words "drop" and "passthrough" (make_pipeline("passthrough",
    Ridge())), at least one estimator."""
    var made = False
    for i in range(json_count(doc, node)):  # small-loop(the listed steps)
        var item = json_item(doc, node, i)
        if _is_estimator(doc, item):
            made = True
        elif not json_string_is(doc, item, "drop") and not json_string_is(doc, item, "passthrough"):
            return False
    return made


def _objects_inside(doc: JsonDoc, node: Int, who: String, key: String) raises -> List[Int]:
    """The nodes of the estimators somewhere inside a nested value, in the order they are written. A mark of the node's own
    arguments ("@input") inside a value is refused in words."""
    var found = List[Int]()
    var waiting: List[Int] = [node]
    while len(waiting) > 0:  # small-loop(the nodes of one argument)
        var at = waiting.pop()
        var kind = json_kind(doc, at)
        if kind != JSON_ARRAY and kind != JSON_OBJECT:
            continue
        if kind == JSON_OBJECT and _is_estimator(doc, at):
            found.append(at)
            continue
        for i in range(json_count(doc, at) - 1, -1, -1):  # small-loop(one list's items or mapping's entries, last first)
            # (any other name is the caller's data: class_weight={"@new": 2.0} for a class of that name)
            if kind == JSON_OBJECT and doc.names[at][i] == FN_INPUT_MARK:
                raise Error("TypeError: Session.function: " + who + ": argument '" + key + "': '" + doc.names[at][i]
                    + "' marks an argument of the node itself, not a value inside one")
            waiting.append(doc.kids[at][i])
    return found^


def _rebuilt_state(doc: JsonDoc, node: Int, who: String, class_name: String) raises -> Int:
    """Lane w1098: the state that {"@rebuilt": h} names in the place of a saved state's words: one this session rebuilt from
    a program file, once, and holds until it closes (autograd/program_states.mojo). 0 for any other value. The table
    refuses a handle that is not live, and another class is refused in words. Once per node per session."""
    var mark = json_member(doc, node, FN_REBUILT_MARK)
    if mark < 0:
        return 0
    if json_count(doc, node) != 1 or json_kind(doc, mark) != JSON_NUMBER or not json_integer_token(doc.text[mark]):
        raise Error("TypeError: Session.function: " + who + ": \"@rebuilt\" is written by Session.load_program alone")
    var state = json_number_int(doc, mark)
    var entry = member_state_find(state)
    if _class_word(entry[].record.name) != _class_word(class_name):
        raise Error("TypeError: Session.function: " + who + ": the rebuilt state is a " + entry[].record.name + "'s, not a "
            + class_name + "'s")
    return state


def member_value(doc: JsonDoc, node: Int, who: String, key: String, mut states: List[Int],
                 mut families: List[Int], steps: Bool) raises -> SchemaValue:
    """A JSON value of a call or of a construction as its named value (core/json_schema_value.mojo `json_call_value`), and
    an object of the library: {"@make": "<Class>", its arguments}, made here ONCE through the library's own construction
    (mojolearn_estimator_new_named), the objects its arguments name before it, and appended to `states` / `families`,
    which the caller frees with the node's plan (a meta-estimator clones or holds what it is given); a list of them; one
    inside a nested value; or, with `steps` (an estimator's arguments), a list of [name, step] pairs. A fitted one is loaded
    from its saved words, and one that the session lends is the place each call fills (module note; `member_lent_places`
    finds it). THE one maker of {"@make": ...} for function and estimator nodes (lane w888: lanes w883, w885 and w887 each
    wrote one). Once per argument per node per session."""
    var from_input = _lent_input(doc, node)
    if from_input >= 0:
        var place: List[Int64] = [Int64(_LENT_FIRST + from_input)]
        return SchemaValue(SCHEMA_VALUE_ESTIMATOR, place^, List[String]())
    if json_kind(doc, node) == JSON_OBJECT and json_member(doc, node, FN_MAKE_MARK) >= 0:
        var made = json_member(doc, node, FN_MAKE_MARK)
        if json_kind(doc, made) != JSON_STRING:
            raise Error("TypeError: Session.function: " + who + ": argument '" + key + "': an estimator is "
                + "{\"@make\": \"<Class>\", its arguments}")
        var saved = json_member(doc, node, FN_STATE_MARK)
        if saved >= 0:
            var rebuilt = _rebuilt_state(doc, saved, who, json_string(doc, made))
            if rebuilt != 0:  # lane w1098: a loaded program's, the session's own: `states` does not list it
                var kept: List[Int64] = [Int64(rebuilt)]
                return SchemaValue(SCHEMA_VALUE_ESTIMATOR, kept^, List[String]())
            var bytes = _saved_bytes(who, doc, saved)
            var loaded_family = 0
            var loaded = verify_c_loaded(bytes, json_string(doc, made), True, loaded_family)
            states.append(loaded)
            families.append(loaded_family)
            var fitted: List[Int64] = [Int64(loaded)]
            return SchemaValue(SCHEMA_VALUE_ESTIMATOR, fitted^, List[String]())
        var keys = List[String]()
        var values = List[SchemaValue]()
        for j in range(json_count(doc, node)):  # small-loop(the construction's arguments)
            if doc.names[node][j] == FN_MAKE_MARK:
                continue
            var name = doc.names[node][j].copy()
            values.append(member_value(doc, doc.kids[node][j], who, name, states, families, True))
            keys.append(name^)
        var family = 0
        var state = verify_c_new(json_string(doc, made), keys, values, family)
        states.append(state)
        families.append(family)
        var handles: List[Int64] = [Int64(state)]
        return SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
    if json_kind(doc, node) == JSON_ARRAY and json_count(doc, node) > 0:
        var named = steps and _step_pairs(doc, node)
        var words = steps and not named and _estimators_and_words(doc, node)
        if named or words or _is_estimator(doc, json_item(doc, node, 0)):
            var handles = List[Int64]()
            var names = List[String]()
            for i in range(json_count(doc, node)):  # small-loop(the listed estimators)
                var item = json_item(doc, node, i)
                if named:
                    names.append(json_string(doc, json_item(doc, item, 0)))
                    item = json_item(doc, item, 1)
                if (named or words) and json_kind(doc, item) == JSON_STRING:
                    var word = SCHEMA_HANDLE_DROP if json_string_is(doc, item, "drop") else SCHEMA_HANDLE_PASSTHROUGH
                    handles.append(Int64(word))
                    continue
                if not _is_estimator(doc, item):
                    raise Error("TypeError: Session.function: " + who + ": argument '" + key + "': each estimator is "
                        + "{\"@make\": \"<Class>\", its arguments}")
                var one = member_value(doc, item, who, key, states, families, steps)
                handles.append(one.handles[0])
            return SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, handles^, names^)
    var inside = _objects_inside(doc, node, who, key)
    var objects = List[Int64](capacity=max(len(inside), 1))
    for k in range(len(inside)):  # small-loop(the estimators inside one argument: none for most)
        var one = member_value(doc, inside[k], who, key, states, families, True)
        objects.append(one.handles[0])
    return json_call_value(doc, node, who, key, inside, objects)


def _saved_bytes(who: String, doc: JsonDoc, node: Int) raises -> List[UInt8]:
    """The bytes the words [n, w0, w1, ...] hold, eight a word, the first the lowest."""
    var count = json_count(doc, node)
    var n = 0
    if count > 0 and json_kind(doc, json_item(doc, node, 0)) == JSON_NUMBER:
        n = json_number_int(doc, json_item(doc, node, 0))
    if n <= 0 or count != 1 + (n + 7) // 8:
        raise Error("ValueError: Session.function: " + who + ": \"@state\" is {\"@input\": i} or the words of a saved "
            + "state (Session.function_value of a state)")
    var bytes = List[UInt8](capacity=n + 8)
    for i in range(1, count):  # small-loop(a saved state's words, once per node per session)
        var item = json_item(doc, node, i)
        if json_kind(doc, item) != JSON_NUMBER or not json_integer_token(doc.text[item]):
            raise Error("TypeError: Session.function: " + who + ": \"@state\": a word that is not a whole number")
        # (lane w1098: the lowest int64, eight bytes of a saved state that are -0.0's, is a word like any other: the JSON
        # reader's whole numbers end one above it, so a model that held one in a word's place was refused)
        var word = Int.MIN if doc.text[item] == "-9223372036854775808" else json_number_int(doc, item)
        for b in range(8):  # small-loop(one word's bytes)
            bytes.append(UInt8((word >> (8 * b)) & 255))
    while len(bytes) > n:  # small-loop(the last word's padding)
        _ = bytes.pop()
    return bytes^


def member_state_words(family: Int, state: Int) raises -> ResultArray:
    """The saved state as the words a node's "@state" takes: [n, then the n bytes, eight a word], int64. Once per
    Session.function_value of a state."""
    var bytes = verify_c_saved_bytes(family, state, True)
    var n = len(bytes)
    var words = 1 + (n + 7) // 8
    var data = List[UInt8](capacity=8 * words)
    for b in range(8):  # small-loop(the count's bytes)
        data.append(UInt8((n >> (8 * b)) & 255))
    data.extend(Span(bytes))
    while len(data) < 8 * words:  # small-loop(the last word's padding)
        data.append(UInt8(0))
    return ResultArray(String("array"), MEMBER_I64, 1, words, 0, data^)


# ------------------------------------------------------------------ the plan


def member_plan_read(name: String, arguments: String, mut target: MemberTarget, mut keys: List[String],
                     mut values: List[SchemaValue], mut array_keys: List[String], mut array_inputs: List[Int],
                     mut args: FnArgs, mut out_names: List[String], mut out_kinds: List[Int], mut n_scalars: Int,
                     mut states: List[Int], mut families: List[Int]) raises:
    """The target, the named values, the arrays and the outputs of the estimator node `name` with these arguments. What the
    method is, and what it answers, are the library's own answers (mojolearn_estimator_method, _method_output), asked
    here once; an unknown class or member is refused in its words. Once per node per session."""
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=arguments.byte_length())
    raw.extend(arguments.as_bytes())
    var root = json_parse(doc, raw)
    if json_kind(doc, root) != JSON_OBJECT:
        raise Error("TypeError: Session.function: arguments must be a mapping of argument names to their values")
    var made = json_member(doc, root, FN_NEW_MARK)
    var given = json_member(doc, root, FN_STATE_MARK)
    if made >= 0:
        # (a language whose empty mapping is its empty list sends that)
        var none = json_kind(doc, made) == JSON_ARRAY and json_count(doc, made) == 0
        if (json_kind(doc, made) != JSON_OBJECT and not none) or json_count(doc, root) != 1:
            raise Error("TypeError: Session.function: " + name + ": {\"@new\": {its arguments}} makes the estimator; "
                + "call its method on the state that answers")
        target.kind = MEMBER_NEW
        target.class_name = name.copy()
        var signature = String("")
        _ = verify_c_member_signature(name, signature)
        target.class_word = _class_word(member_class_made(name, signature))
        for i in range(json_count(doc, made)):  # small-loop(the construction's arguments)
            var key = doc.names[made][i].copy()
            var one = doc.kids[made][i]
            if fn_value_marker(doc, one):  # lane w1097: A SETTING THAT IS A TENSOR, filled at each call
                fn_value_argument(name, key, doc, one, len(target.new_values), args)
                target.new_values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
            else:
                target.new_values.append(member_value(doc, one, name, key, states, families, True))
            target.new_keys.append(key^)
        member_lent_places(target.new_values, args.used, target.lent)
        _state_output(out_names, out_kinds)
        return
    if given < 0:
        raise Error("TypeError: Session.function: " + name + ": \"@new\" and \"@state\" are arguments of the node itself")
    var rebuilt = _rebuilt_state(doc, given, name, name)  # (lane w1098: 0 but for a node of a loaded program)
    if json_kind(doc, given) == JSON_ARRAY or rebuilt != 0:
        if json_count(doc, root) != 1:
            raise Error("TypeError: Session.function: " + name + ": a saved state takes no other argument; call a "
                + "method on the state that answers")
        target.kind = MEMBER_SAVED
        target.class_name = name.copy()
        target.class_word = _class_word(name)
        if rebuilt != 0:
            target.state = rebuilt
            target.family = member_state_find(rebuilt)[].family
        else:
            var bytes = _saved_bytes(name, doc, given)
            target.state = verify_c_loaded(bytes, name, True, target.family)
            states.append(target.state)
            families.append(target.family)
        target.on_gpu = verify_c_state_on_gpu(target.family, target.state)
        _state_output(out_names, out_kinds)
        return
    var dot = name.rfind(".")
    if dot <= 0:
        raise Error("ValueError: Session.function: " + name + ": \"@state\": {\"@input\": i} is given to a method or an "
            + "attribute of the class (\"" + name + ".transform\")")
    target.class_name = String(name[byte=:dot])
    target.class_word = _class_word(target.class_name)
    target.member = String(name[byte=dot + 1:])
    var own_object = json_kind(doc, given) == JSON_OBJECT and json_member(doc, given, FN_MAKE_MARK) >= 0
    if own_object:
        # lane w998 (a loaded program as a node, and any estimator of the caller's own a method is called on): the object
        # is made ONCE, here, from its saved words or its settings (`member_value`, the one maker) and held by the node's
        # plan for the session's life; each call runs on it as on a saved state, the session's one copy. One of another
        # class is refused before anything runs, and so is a method that CHANGES a description's copy (below, lane
        # w998a). Lane w1009: with "@own" the object is the caller's own ITSELF (module note THE CALLER'S OWN OBJECT):
        # nothing is made, `states` does not list it (the plan never frees it), and the method runs on it in place
        if json_member(doc, given, FN_OWN_MARK) >= 0:
            var own_family = 0
            var own_class = target.class_name.copy()
            target.state = _own_state(doc, given, name, own_class, own_family)
            target.family = own_family
            target.borrowed = True
        else:
            var own = member_value(doc, given, name, String(FN_STATE_MARK), states, families, True)
            target.state = Int(own.handles[0])
            target.family = member_state_find(target.state)[].family  # (lane w1098: a rebuilt one is not in `families`)
        if _class_word(verify_c_state_class(target.state)) != target.class_word:
            raise Error("TypeError: Session.function: " + name + ": the object given is a "
                + verify_c_state_class(target.state) + ", not a " + target.class_name)
        target.on_gpu = verify_c_state_on_gpu(target.family, target.state)
        fn_state_held(String(FN_STATE_MARK), array_keys, array_inputs, args)
    else:
        fn_state_argument(name, FN_STATE_MARK, doc, given, array_keys, array_inputs, args)
    var words = List[Int]()
    try:
        words = verify_c_method(target.class_name, target.member)
    except error:
        # no method: a fitted attribute, given the state alone (an unknown name is refused, as an attribute, by its read)
        if json_count(doc, root) != 1:
            raise error^
        target.kind = MEMBER_ATTRIBUTE
        out_names.append(target.member.copy())
        out_kinds.append(_KIND_ARRAY)
        return
    target.kind = MEMBER_METHOD
    target.op = words[0]
    target.inputs = words[2]
    # (lane w937a: the schema's own word, tools/ops/gen_member_schema.py `method_changes_state`; was four tests of the
    # operation, the output and the method's name here)
    target.changes = (words[2] & SCHEMA_INPUT_CHANGES_STATE) != 0
    if (words[2] & SCHEMA_INPUT_CHANGES_STATE_WHEN) != 0:
        # lane w1439 (the schema's "changes_state_when"; one masked test for every other method): the setting and its
        # values, read once here. Where the node's state is known now (an object of the caller's own), the state's own
        # setting decides `changes` as the method's word decides it for every other method; where the state is a value
        # of the graph, known when the node runs, `member_call` reads the setting then
        _changes_when_read(target)
        if own_object:
            target.changes = _setting_changes(target, target.state)
        # lane w1446 (audit w1445, F2 and F4): whether `member_call` asks the setting again, decided here once: a plan that
        # answers no changed state, of a state of the graph or of the caller's own object (the plan is kept for the
        # session, and the caller may set the object's setting between two calls)
        target.asks_setting = (target.when_param.byte_length() > 0 and not target.changes
                               and (target.state == 0 or target.borrowed))
    target.fits = words[0] == MEMBER_OP_FIT
    target.in_block = (words[0] != MEMBER_OP_FIT and words[0] != MEMBER_OP_PARTIAL_FIT
                       and (words[2] & (SCHEMA_INPUT_X | SCHEMA_INPUT_Y)) == 0)
    if target.changes and own_object and not target.borrowed:
        # lane w998a: A DESCRIPTION IS NOT THE CALLER'S OBJECT. These arguments hold the object's DESCRIPTION (its
        # settings, or its saved words), and the plan's object is made from that. In the reference a method that changes
        # its object changes THE object the caller holds (after `pca.fit(X)` the caller's pca is fitted); here it could
        # only change the plan's copy, and the caller's object would silently stay as it was. Refused in words, with the
        # two ways that do what the reference does. Lane w1009: a call made on the object itself (the binder's "@own",
        # which a caller of Session.function gets for every method that changes its object) is served above; this
        # refusal is left for a C caller that wrote a description itself. (Before lane w998a: the method ran on a copy
        # made by a save and a load, and the caller's object stayed unfitted.) The object made above is the plan's
        # (`states`): freed with it by the caller's refusal path
        raise Error("TypeError: Session.function: " + name + ": " + target.member + " changes its " + target.class_name
            + ", and the " + target.class_name + " given is an object of the caller's own: a node holds a copy made "
            + "from its settings or its saved words, so the caller's object would stay as it was. Make the "
            + target.class_name + " in the session (the node \"" + target.class_name + "\": its output \"state\" is the "
            + "first argument of its methods, and " + target.member + " answers the changed one), or call "
            + target.member + " on the object itself")
    # (lane w938a: an encoder's inverse_transform answers texts when a column of texts was fitted: the state says it)
    target.texts = (words[0] == MEMBER_OP_NAMES or words[0] == MEMBER_OP_INVERSE_TRANSFORM
                    or words[3] == SCHEMA_OUTPUT_RESULT or words[4] == RESULT_DTYPE_TEXT
                    or words[5] == SCHEMA_ROLE_CLASS_CODES)
    if words[0] == MEMBER_OP_FIT:
        target.flags = words[1]
    elif words[6] >= 0:
        target.flags = words[6] + 1
    if words[3] != SCHEMA_OUTPUT_SELF:
        var count = 1
        var k = 0
        while k < count:  # small-loop(the method's outputs)
            var rank = 0
            var out_name = verify_c_method_output(target.class_name, target.member, k, count, rank)
            if rank == -1:
                # lane w933 (round r47): an output that is the estimator itself, listed among a method's outputs (a
                # layer's set_weights, load_state_dict, eval, train: "outputs": [{"kind": "self"}]): the method changes
                # its estimator and the node answers the state to use from there on, as for the one-output form above
                # (words[3] SCHEMA_OUTPUT_SELF). It was taken for a number, the node answered no state, and the next
                # call's "@state" was refused as no state of the graph. Once per node, at its build
                k += 1
                continue
            if words[0] == MEMBER_OP_NAMES:
                # (lanes w935, w933a: get_feature_names_out's texts are its RESULT's field "names", core/member_names.mojo,
                # where the C entry names a method's one output after the method: no field was found, and the node was
                # refused "answered no array of numbers in this call")
                out_name = String("names")
            out_names.append(out_name^)
            if (words[7] >> k) & 1 != 0:
                target.made.append(k)
                target.made_names.append(out_names[len(out_names) - 1].copy())
            var number = rank == 0 or words[3] == SCHEMA_OUTPUT_SCALAR
            out_kinds.append(_KIND_SCALAR if number else _KIND_ARRAY)
            if number:
                n_scalars = 1  # (a call has one value word; any further number is a field of its RESULT)
            k += 1
    if target.changes:
        _state_output(out_names, out_kinds)
    var columns = List[String]()
    var said = False  # (X's column names given by name: a data frame of numbers, or one whose columns have no names)
    for i in range(json_count(doc, root)):  # small-loop(the method's arguments)
        if doc.kids[root][i] == given:
            continue
        var key = doc.names[root][i].copy()
        var node = doc.kids[root][i]
        if fn_array_marker(doc, node):
            fn_array_argument(name, key, doc, node, array_keys, array_inputs, args)
            if key != "X":  # (y given as a table: its column's name is none of X's features)
                args.column_names.clear()
            elif len(args.column_names) > 0:
                columns = args.column_names.copy()
                args.column_names.clear()
            continue
        if key == String(MEMBER_FEATURE_NAMES):
            columns = _names_given(name, doc, node)
            said = True
            continue
        values.append(member_value(doc, node, name, key, states, families, True))
        keys.append(key^)
    member_lent_places(values, args.used, target.lent)
    # the names of X's columns, as every adapter gives them (capi "feature_names_in"): a fit keeps them, and a
    # ColumnTransformer takes its columns by them
    for k in range(0 if said else len(array_keys)):  # small-loop(the call's arrays)
        if array_keys[k] == "X" and args.forms[k] == FN_ARG_TABLE:
            columns = args.tables[args.parts[k]].names.copy()
    args.column_names = columns.copy()
    if len(columns) > 0:
        var named = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String(""))
        for c in range(len(columns)):  # small-loop(X's columns, once per node per session)
            named.text += (chr(31) if c > 0 else "") + columns[c]
        named.texts = columns^
        keys.append(String(MEMBER_FEATURE_NAMES))
        values.append(named^)


def member_class_made(name: String, signature: String) -> String:
    """The class a construction by `name` makes: its own, or the one a named constructor (make_pipeline: Pipeline) makes,
    the last part of its published signature (tools/ops/gen_member_schema.py `class_signature_text`)."""
    var bar = signature.rfind("|")
    if bar < 0 or bar + 1 >= signature.byte_length():
        return name.copy()
    return String(signature[byte=bar + 1:])


def _class_word(name: String) -> Int:
    """A class's name as one word (FNV-1a, as a node's key)."""
    var h = UInt64(0xCBF29CE484222325)
    var view = name.as_bytes()
    for i in range(len(view)):  # small-loop(one class name's bytes, once per node per session)
        h = _fnv(h, UInt64(view[i]))
    return Int(bitcast[DType.int64](h))


def _state_output(mut out_names: List[String], mut out_kinds: List[Int]):
    out_names.append(String(MEMBER_STATE_OUTPUT))
    out_kinds.append(_KIND_STATE)


def member_token() -> ResultArray:
    """The value of the output "state": one int32 word, 1 (module note)."""
    var data: List[UInt8] = [UInt8(1), UInt8(0), UInt8(0), UInt8(0)]
    return ResultArray(String(MEMBER_STATE_OUTPUT), MEMBER_I32, 1, 1, 0, data^)


# ------------------------------------------------------------------ the call


def _described(address: Int, dtype: Int, extents: List[Int64], rank: Int) -> List[Int64]:
    """The words of a `mojolearn_strided` over one lent array in C order."""
    var words = List[Int64](length=_STRIDED_WORDS, fill=Int64(0))
    words[0] = Int64(address)
    words[1] = Int64(dtype)
    words[2] = Int64(rank)
    var step = member_dtype_bytes(dtype)
    for k in range(rank - 1, -1, -1):  # small-loop(one array's axes: at most 8)
        words[6 + k] = extents[k]
        words[14 + k] = Int64(step)
        step *= Int(extents[k])
    return words^


def _rest(extents: List[Int64], rank: Int) -> Int:
    """The product of the extents after the first (0 for a vector)."""
    if rank < 2:
        return 0
    var n = 1
    for k in range(1, rank):  # small-loop(one array's axes: at most 8)
        n *= Int(extents[k])
    return n


def _named_array(who: String, key: String, address: Int, dtype: Int, extents: List[Int64], rank: Int) raises -> SchemaValue:
    """An array argument the C entry takes as a named value (partial_fit's classes, a forecaster's regressors, a
    sequence's lengths): its elements as the value holds them. Once per such argument per call."""
    var count = 1
    for k in range(rank):  # small-loop(one array's axes: at most 8)
        count *= Int(extents[k])
    var numbers = List[Float64](capacity=max(count, 1))
    var exact = List[Int64]()
    if dtype == MEMBER_F32:
        for v in fn_lent[DType.float32](address, count):  # admission: one argument's elements, once per call
            numbers.append(Float64(v))
    elif dtype == MEMBER_F64:
        for v in fn_lent[DType.float64](address, count):  # admission: as above
            numbers.append(v)
    elif dtype == MEMBER_I32:
        for v in fn_lent[DType.int32](address, count):  # admission: as above
            exact.append(Int64(v))
            numbers.append(Float64(v))
    elif dtype == MEMBER_I64:
        for v in fn_lent[DType.int64](address, count):  # admission: as above
            exact.append(v)
            numbers.append(Float64(v))
    else:
        raise Error("TypeError: Session.function: " + who + ": argument '" + key + "' is float32, float64, int32 or "
            + "int64")
    var value: SchemaValue
    if rank < 2:
        value = SchemaValue(numbers^)
    else:
        value = SchemaValue(SCHEMA_VALUE_ARRAY, numbers^, _rest(extents, rank), List[String]())
    if len(exact) > 0:
        value.exact = exact^
    elif rank < 2:
        value.kind = SCHEMA_VALUE_ARRAY
    return value^


def _table_numbers(who: String, key: String, address: Int, rows: Int, cols: Int, mut dtype: Int) raises -> List[Int64]:
    """A table given for an argument that is no X (y as a data frame), as the matrix of its columns in C order, eight bytes a
    number, `dtype` what they are: int64 when every column holds whole numbers, else float64. The table's words are
    autograd/function_args.mojo `fn_lend_table`'s. A column of texts is refused by name. Once per such argument per call: one
    pass a column and one to lay them by rows, each over the cores (core/member_convert.mojo)."""
    var words = fn_lent[DType.int64](address, 6)
    var pieces = fn_lent[DType.int64](Int(words[3]), 12 * cols)
    dtype = MEMBER_I64
    for c in range(cols):  # small-loop(the table's columns)
        if pieces[12 * c] != Int64(1):  # MOJOLEARN_COLUMN_NUMBERS
            raise Error("TypeError: Session.function: " + who + ": argument '" + key + "' is given as a table whose column "
                + String(c) + " is no column of numbers; give that column alone, as a list of texts")
        var held = Int(fn_lent[DType.int64](Int(pieces[12 * c + 4]), 2)[1])
        if held == MEMBER_F32 or held == MEMBER_F64 or held == MEMBER_F16:
            dtype = MEMBER_F64
    var by_column = List[Int64](length=max(rows * cols, 1), fill=Int64(0))
    var at = Int(by_column.unsafe_ptr())
    for c in range(cols):  # small-loop(the table's columns)
        var column = fn_lent[DType.int64](Int(pieces[12 * c + 4]), 2)
        member_convert(Int(column[0]), Int(column[1]), 1, at + 8 * rows * c, dtype, rows, 1, False)
    if cols == 1:
        return by_column^
    # (a matrix of cols x rows in C order, written by columns, is the rows x cols one in C order)
    var by_row = List[Int64](length=max(rows * cols, 1), fill=Int64(0))
    member_convert(at, dtype, rows, Int(by_row.unsafe_ptr()), dtype, cols, rows, True)
    _ = len(by_column)  # read through its address above (AGENTS.md part 6)
    return by_row^


def _text_items(address: Int, count: Int, mut rest: CArrayBlock) raises:
    """A list of texts given as X: one entry named X a text, its bytes without the closing NUL (how every caller hands a
    text method its documents)."""
    var at = address
    for _ in range(count):  # small-loop(the call's texts)
        var n = 0
        while True:  # small-loop(one text's bytes)
            if fn_lent[DType.uint8](at + n, 1)[0] == UInt8(0):
                break
            n += 1
        var dims: List[Int] = [n]
        rest.add(String("X"), at, MEMBER_U8, dims)
        at += n + 1


struct _Given(Movable):
    """X, y and the weights of one call as the C entry takes them; an array that is not given is 0. The words that describe
    each are a list of their own here (`x_words`, ..), written once: nothing an address was taken of grows or moves."""
    var x_words: List[Int64]
    var y_words: List[Int64]
    var w_words: List[Int64]
    var x: Int
    var rows: Int
    var cols: Int
    var x_dtype: Int
    var y: Int
    var y_rows: Int
    var y_cols: Int
    var y_dtype: Int
    var w: Int
    var w_len: Int
    var w_dtype: Int

    def __init__(out self):
        self.x_words = List[Int64]()
        self.y_words = List[Int64]()
        self.w_words = List[Int64]()
        self.x = 0
        self.rows = 0
        self.cols = 0
        self.x_dtype = MEMBER_F32
        self.y = 0
        self.y_rows = 0
        self.y_cols = 0
        self.y_dtype = MEMBER_F32
        self.w = 0
        self.w_len = 0
        self.w_dtype = MEMBER_F32


def _texts_of(field: ResultArray) raises -> List[String]:
    """A TEXT field's NUL-ended values."""
    var texts = List[String]()
    var one = List[UInt8]()
    for b in range(len(field.data)):  # small-loop(a few names' bytes)
        if field.data[b] == UInt8(0):
            texts.append(String(from_utf8=Span(one)))
            one.clear()
        else:
            one.append(field.data[b])
    return texts^


def member_text_value(field: ResultArray) raises -> SchemaValue:
    """Lane w998: a TEXT field's values as the VALUE a function's parameter takes (signal.choose_conv_method's word given
    as signal.convolve's method): one text, or a list of them as the core holds one (`member_plan_read`'s column names).
    Once per such value per call."""
    var texts = _texts_of(field)
    if len(texts) == 1:
        return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, texts[0].copy())
    var value = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String(""))
    for c in range(len(texts)):  # small-loop(one answer's texts)
        value.text += (chr(31) if c > 0 else "") + texts[c]
    value.texts = texts^
    return value^


def _attribute_states(fields: List[ResultArray], member: String, mut held: MemberHeld) raises -> Bool:
    """Whether an attribute's fields are NEW states (core/member_result.mojo `member_result_form`: an int64 field of the
    handles beside "family", and the names of a mapping's), which `held` then owns, each an answer of the node: the
    attribute's own name for one state, "estimators_.0" or "named_steps.scaler" for one of several. One pass over the
    attribute's fields a read, by name."""
    var by = String("")
    var names_by = String("")
    for i in range(len(fields)):  # small-loop(the attribute's fields: one, or a list's items)
        if fields[i].name == "@handles":
            by = _texts_of(fields[i])[0].copy()
        elif fields[i].name == "@names":
            names_by = _texts_of(fields[i])[0].copy()
    if by.byte_length() == 0:
        return False
    var at = -1
    var family = -1
    var names = List[String]()
    for i in range(len(fields)):  # small-loop(as above)
        if fields[i].name == by:
            at = i
        elif fields[i].name == "family":
            family = i
        elif names_by.byte_length() > 0 and fields[i].name == names_by:
            names = _texts_of(fields[i])
    if at < 0 or family < 0 or fields[at].dtype != MEMBER_I64 or fields[family].dtype != MEMBER_I64:
        raise Error("RuntimeError: Session.function: " + member + ": the states of the attribute are not described")
    var count = min(fields[at].count(), fields[family].count())
    var handles = fn_lent[DType.int64](Int(fields[at].data.unsafe_ptr()), count)
    var families = fn_lent[DType.int64](Int(fields[family].data.unsafe_ptr()), count)
    # (the core writes one state as a list of one: best_estimator_ is one estimator, estimators_ a list, by its name)
    var several = count != 1 or len(names) > 0 or member.endswith("s") or member.endswith("s_")
    for k in range(count):  # small-loop(the attribute's states)
        if handles[k] == Int64(0):
            continue  # (a step given as 'passthrough' or 'drop': no estimator in its place)
        var name = member.copy()
        if several:
            name += "." + (names[k] if k < len(names) else String(k))
        held.answered.append(MemberAnswered(Int(families[k]), Int(handles[k]), 0, k if several else -1, name^))
    return True


def member_texts_marked(handle: Int) raises:
    """The TEXT fields of a member's answer (feature_names_in_, get_feature_names_out, the labels of a fit on texts), which are
    no tensor's values, given one: field "names" goes as "names.texts", and beside it stands "names.@texts", the number of
    its texts, an int64 word, whose tensor names them from there on: Session.function_value of it answers the texts, and a
    later node reads them in place, {"@text": "names.texts", "@input": i}, or, where a function takes a value, as that
    value, {"@value": i} (autograd/ops_api.mojo `_function_values`). One pass over the answer's fields, only for a
    member whose answer may hold texts (`MemberTarget.texts`), for an attribute, and (lane w998) for a FUNCTION that
    answered no array of numbers (signal.choose_conv_method's word, metrics.classification_report's text). A field
    already marked is left as it is."""
    if handle == 0:
        return
    var kept = result_at(handle)
    for i in range(len(kept[].arrays)):  # small-loop(the RESULT's fields: a handful)
        if (kept[].arrays[i].dtype != RESULT_DTYPE_TEXT or kept[].arrays[i].name.startswith("@")
                or kept[].arrays[i].name == RESULT_NOTICES or kept[].arrays[i].name.endswith(".texts")):
            continue
        var name = kept[].arrays[i].name.copy()
        var count = kept[].arrays[i].count()
        var data = List[UInt8](capacity=8)
        for b in range(8):  # small-loop(one word's bytes)
            data.append(UInt8((count >> (8 * b)) & 255))
        kept[].arrays[i].name = name + ".texts"
        kept[].arrays.append(ResultArray(name + "." + String(MEMBER_TEXTS_OUTPUT), MEMBER_I64, 1, 1, 0, data^))


def _method_states(target: MemberTarget, handle: Int, mut held: MemberHeld) raises:
    """The new states a method answered (two int64 words, the family and the state, in the field of the output's name):
    `held`'s from here on."""
    if handle == 0:
        return
    var kept = result_at(handle)
    for j in range(len(target.made)):  # small-loop(the method's outputs that are states: one)
        for i in range(len(kept[].arrays)):  # small-loop(the RESULT's fields: a handful)
            ref field = kept[].arrays[i]
            if field.name != target.made_names[j] or field.dtype != MEMBER_I64 or field.count() < 2:
                continue
            var words = fn_lent[DType.int64](Int(field.data.unsafe_ptr()), 2)
            if words[1] != Int64(0):
                held.answered.append(MemberAnswered(Int(words[0]), Int(words[1]), target.made[j], -1, field.name.copy()))


def _field_word(data: List[UInt8], w: Int) -> Int:
    """Int64 word `w` of a field's little-endian bytes."""
    var word = 0
    for b in range(8):  # small-loop(the 8 bytes of one word)
        word |= Int(data[8 * w + b]) << (8 * b)
    return word


def member_function_states(out_names: List[String], out_kinds: List[Int], mask: Int,
                           answer: Optional[FunctionResultPtr], scalars: List[Float64], mut held: MemberHeld) raises:
    """Lane w998: THE STATES A FUNCTION ANSWERED (import_model's program, importers.onnx.read's graph,
    adapters.h5ad.read_h5ad's data: an output of kind state, whose field holds two int64 words, the family and the state;
    lm_corpus.prepare's corpus, check_cv's splitter: a state answered as a number, in its field or in the call's values),
    `held`'s from here on, each an answer of the node as a method's new state is (`_method_states`): a tensor that stands
    for it, which a later node names as its "@state", and Session.function_value saves. `out_names`, `out_kinds`: the
    function's visible outputs; `mask`: bit k set for an output k that is a state (lane w998a: the plan's one word holds
    it, autograd/function_node.mojo FN_SP_STATE_SHIFT, so the plan keeps no list for it). One the call was given and
    answered back is marked borrowed. WHO FREES A STATE: `held`, the node's record, each once (`member_release`: when
    the call's answer is refused after this, when the graph is reset, when the session closes); a borrowed one is
    freed by its other owner alone. `answer`: the call's RESULT, which the caller found (none: the call kept none). One
    pass over its fields a state output, name compares only; reached by a function that has such an output."""
    var s = 0  # the place of output k among the call's values
    for k in range(len(out_names)):  # small-loop(the function's visible outputs)
        var scalar_at = -1
        if out_kinds[k] == _KIND_SCALAR:
            scalar_at = s
            s += 1
        if ((mask >> k) & 1) == 0:
            continue
        var family = -1
        var state = 0
        var given = False
        if answer:
            var kept = answer.value()
            var mark = String("@given.") + out_names[k]
            for i in range(len(kept[].arrays)):  # small-loop(the RESULT's fields: a handful)
                if kept[].arrays[i].name == mark:
                    given = True
                elif (kept[].arrays[i].name == out_names[k] and kept[].arrays[i].dtype == MEMBER_I64
                        and len(kept[].arrays[i].data) >= 8):
                    # (the words read from the field's bytes, eight a word, the lowest first: no address is taken)
                    if len(kept[].arrays[i].data) >= 16:
                        family = _field_word(kept[].arrays[i].data, 0)
                        state = _field_word(kept[].arrays[i].data, 1)
                    else:
                        state = _field_word(kept[].arrays[i].data, 0)
        if state == 0 and scalar_at >= 0 and scalar_at < len(scalars):
            var said = scalars[scalar_at]
            if said == said and said >= 4294967296.0:  # (a state's handle is 2^32 or more; an absent one is NaN or 0)
                state = Int(said)
        if state == 0:
            continue  # (not in this call: the output stays what the call answered)
        if family < 0:
            family = member_state_find(state)[].family
        var answered = MemberAnswered(family, state, k, -1, out_names[k].copy())
        answered.borrowed = given
        held.answered.append(answered^)
    _states_named(held)


def _states_named(mut held: MemberHeld) raises:
    """Each answered state's class, as one word, and where it runs: asked of the library once per state."""
    for k in range(len(held.answered)):  # small-loop(the states one call answered)
        held.answered[k].class_word = _class_word(verify_c_state_class(held.answered[k].state))
        held.answered[k].on_gpu = verify_c_state_on_gpu(held.answered[k].family, held.answered[k].state)


def _own_copy(class_name: String, mut held: MemberHeld) raises:
    """The state of `held` replaced by a copy that this record owns: one save and one load, as a caller makes them. A
    refusal leaves `held` as it was."""
    var family = held.family
    var copy = verify_c_loaded(verify_c_saved_bytes(held.family, held.state, True), class_name, True, family)
    held.family = family
    held.state = copy
    held.owned = True


def _changes_when_read(mut target: MemberTarget) raises:
    """Into `target`: the setting under which its method changes its estimator and the values of it that leave the
    estimator as it was (lane w1439; the schema's "changes_state_when"), as mojolearn_estimator_method_output answers
    them for index -2: the parameter's name, then a newline before each value. Once a node's build, for a method whose
    words hold MOJOLEARN_INPUT_CHANGES_STATE_WHEN."""
    var count = 0
    var rank = 0
    var rest = verify_c_method_output(target.class_name, target.member, -2, count, rank)
    var first = True
    while True:  # small-loop(the setting's name and its few values)
        var cut = rest.find("\n")
        var piece = rest.copy()
        if cut >= 0:
            piece = String(rest[byte=:cut])
        if first:
            target.when_param = piece^
            first = False
        else:
            target.when_not_in.append(piece^)
        if cut < 0:
            break
        var tail = String(rest[byte=cut + 1:])
        rest = tail^


def _setting_text(value: SchemaValue) -> String:
    """A setting's value as the text the schema's "changes_state_when" holds its values in (tools/ops/gen_member_schema.py
    `changes_when_text`): false / true, null, a whole number's digits, a text as it is; "" for a value of another kind,
    which is none of them."""
    if value.kind == SCHEMA_VALUE_NONE:
        return String("null")
    if value.kind == SCHEMA_VALUE_BOOL:
        return String("true") if (value.number != 0.0 or value.integer != 0) else String("false")
    if value.kind == SCHEMA_VALUE_INT:
        return String(Int(value.integer))
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.copy()
    return String("")


def _setting_changes(target: MemberTarget, state: Int) raises -> Bool:
    """Whether `target`'s method changes estimator `state`, by the state's own setting `target.when_param`: it does
    where the setting is none of the values that leave the estimator as it was. One read of the state's setting
    through the C function a caller's get_params reads it by."""
    var held = _setting_text(verify_c_param_value(state, target.when_param))
    for k in range(len(target.when_not_in)):  # small-loop(the values that leave the estimator as it was)
        if target.when_not_in[k] == held:
            return False
    return True


def member_call(target: MemberTarget, name: String, keys: List[String], values: List[SchemaValue], block: CArrayBlock,
                mut scalars: List[Float64], mut held: MemberHeld) raises -> Int:
    """THE CALL of an estimator node (module note): the state made, or the method or the attribute of the state `held`
    names. The RESULT's handle (0: none kept); the call's value word into `scalars`; the warnings it left into `held`.
    A state made here is `held`'s. Refused in the library's words."""
    if target.kind == MEMBER_NEW:
        held.class_word = target.class_word
        held.state = verify_c_new(target.class_name, target.new_keys, target.new_values, held.family)
        held.owned = True
        try:
            held.on_gpu = verify_c_state_on_gpu(held.family, held.state)
        except error:
            member_release(held)
            raise error^
        return 0
    if target.kind == MEMBER_SAVED:
        held.class_word = target.class_word
        held.family = target.family
        held.state = target.state
        held.on_gpu = target.on_gpu
        if target.moves:
            # lane w941: a layer whose training forward moves what it holds (a batch norm's running statistics) would move
            # the session's one copy, and the next run of the program would start from what this one left: the run has a
            # copy, this record's, freed with its graph. One save and one load a run, for such a layer only
            _own_copy(target.class_name, held)
        held.shared = True
        return 0
    if target.changes and held.shared:
        # a method that changes a state never changes the session's one copy of a saved one: it runs on its own copy
        _own_copy(target.class_name, held)
        held.shared = False
        held.source = -1
    if target.asks_setting:
        # lane w1439 (the schema's "changes_state_when"): the node's state is a value of the graph, and its plan answers
        # no changed state (that was decided at its build, before a state was given). Under the setting that makes the
        # method change its estimator the call would move the state it was given without a word: refused, with the ways
        # that do what the reference does. Lane w1446 (audit w1445): the same of an object of the caller's own whose
        # setting was changed after the plan was made (F2); and the test is one Bool decided at the build, where it was a
        # text's length a call (F4). One read of the state's setting a call of such a node
        if _setting_changes(target, held.state):
            member_release(held)
            raise Error("ValueError: Session.function: " + name + ": with " + target.when_param + " set as this "
                + target.class_name + " has it, " + target.member + " changes the estimator (it draws on), and a node "
                + "given the estimator as a state of the graph answers no changed state: the state it was given would "
                + "be moved without a word. Call " + target.member + " on the object itself (it is changed in place, "
                + "as the reference's is), or make the " + target.class_name + " without that setting")
    if target.kind == MEMBER_ATTRIBUTE:
        var shown = verify_c_present(held.state, target.member)
        var kept = result_at(shown)
        var states = False
        try:
            states = _attribute_states(kept[].arrays, target.member, held)
            _states_named(held)
        except error:
            verify_c_result_free(shown)
            member_release(held)
            raise error^
        if states:  # (their handles are no tensor's values: the record holds the states)
            verify_c_result_free(shown)
            return 0
        for i in range(len(kept[].arrays)):  # small-loop(the attribute's fields: one, or a list's items)
            ref one = kept[].arrays[i].name
            if one.startswith("@") or one == target.member or one.startswith(target.member + "."):
                continue
            kept[].arrays[i].name = target.member + "." + kept[].arrays[i].name  # (a list's items are named "0", "1")
        member_texts_marked(shown)
        return shown
    var g = _Given()
    var rest = CArrayBlock()
    var more_keys = List[String]()
    var more_values = List[SchemaValue]()
    var laid = List[List[Int64]]()  # (y or a further array given as a table: the matrix of its columns)
    for k in range(len(block.keys)):  # small-loop(the call's arrays: a few)
        ref key = block.keys[k]
        var address = block.datas[k]
        var dtype = Int(block.dtypes[k])
        var rank = Int(block.ranks[k])
        ref extents = block.extents[k]
        var rows = Int(extents[0])  # (a number's one word is 1)
        if dtype == FN_LAYOUT_TABLE and key != "X":
            laid.append(_table_numbers(name, key, address, rows, Int(extents[1]), dtype))
            address = Int(laid[len(laid) - 1].unsafe_ptr())
        if (target.in_block and (dtype < _LAYOUTS or member_array_lent_method(held.family, target.flags - 1))
                and (key == "y" or (key == "X" and dtype != RESULT_DTYPE_TEXT))):
            # (an array of the method's block, as core/verify_run.mojo's own caller gives it)
            rest.keys.append(key.copy())
            rest.lend(address, dtype, rank, block.shapes[k])
            continue
        if key == "X":
            if dtype == RESULT_DTYPE_TEXT:
                _text_items(address, rows, rest)
                continue
            g.rows = rows
            g.cols = _rest(extents, rank)
            # (a described X: a sparse matrix, a table, or a device record of rows lent where they lie)
            if dtype == C_LAYOUT_SPARSE or dtype == FN_LAYOUT_TABLE or (dtype & DEVICE_ARRAY_OWN) != 0:
                g.x = address
                g.x_dtype = dtype
                continue
            g.x_words = _described(address, dtype, extents, rank)
            g.x = Int(g.x_words.unsafe_ptr())
            g.x_dtype = _STRIDED
        elif key == "y":
            g.y_rows = rows
            g.y_cols = max(_rest(extents, rank), 1)
            if dtype == RESULT_DTYPE_TEXT or (dtype & DEVICE_ARRAY_OWN) != 0:  # (lane w1090: or lent where it lies)
                g.y = address
                g.y_dtype = dtype
                continue
            g.y_words = _described(address, dtype, extents, rank)
            g.y = Int(g.y_words.unsafe_ptr())
            g.y_dtype = _STRIDED
        elif key == "sample_weight":
            g.w_len = rows
            if (dtype & DEVICE_ARRAY_OWN) != 0:  # (lane w1090c: lent where they lie, as y is)
                g.w = address
                g.w_dtype = dtype
                continue
            g.w_words = _described(address, dtype, extents, rank)
            g.w = Int(g.w_words.unsafe_ptr())
            g.w_len = rows
            g.w_dtype = _STRIDED
        elif ((key == "classes" and (target.inputs & SCHEMA_INPUT_CLASSES) != 0)
                or (key == "exog" and (target.inputs & SCHEMA_INPUT_EXOG) != 0)
                or (key == "lengths" and (target.inputs & SCHEMA_INPUT_LENGTHS) != 0)
                or (key == "Y" and target.member == "__call__")  # (a kernel object's Y, a parameter of kind array)
                or (key == "theta" and target.member == "clone_with_theta")):  # (lane w1097: a list of numbers)
            var one = _named_array(name, key, address, dtype, extents, rank)
            if key == "theta":  # (a list of numbers as a caller writes one, not an array of a dtype)
                one = SchemaValue(one.numbers.copy())
            more_values.append(one^)
            more_keys.append(key.copy())
        elif (((held.family == MEMBER_FAMILY_SEQUENCE and target.op != MEMBER_OP_FIT and target.op != MEMBER_OP_PARTIAL_FIT)
                # (lane w1198) a mixed-effects model's AMT .. COV are parameters of its fit too (core/schema/nlme.json)
                or held.family == MEMBER_FAMILY_NLME)
                and (dtype & DEVICE_ARRAY_OWN) == 0):  # (lane w1183: one lent where it lies is an entry of the block, below)
            # lane w1106i: a recurrent network's lengths, h_0 and c_0 of a predict or a step, and the arrays of its
            # load_state_dict, are parameters of the method (core/schema/sequence.json), which the C entry reads as values;
            # before, such a call on tensors was refused ("takes no array block"). A fit takes the same names as arrays
            var one = _named_array(name, key, address, dtype, extents, rank)
            more_values.append(one^)
            more_keys.append(key.copy())
        else:
            rest.keys.append(key.copy())
            rest.lend(address, dtype, rank, block.shapes[k])
    var handle = 0
    try:
        if len(more_keys) == 0:
            handle = _method(target, keys, values, g, rest, scalars, held)
        else:
            var all_keys = keys.copy()
            var all_values = values.copy()
            for k in range(len(more_keys)):  # small-loop(the arrays given as values: one or two)
                all_keys.append(more_keys[k].copy())
                all_values.append(more_values[k].copy())
            handle = _method(target, all_keys, all_values, g, rest, scalars, held)
        if target.texts:
            member_texts_marked(handle)
        if len(target.made) > 0:
            _method_states(target, handle, held)
            _states_named(held)
    except error:
        verify_c_result_free(handle)  # (0: nothing)
        member_release(held)  # (a copy made above; a state another record owns is not freed)
        raise error^
    _ = len(g.x_words) + len(g.y_words) + len(g.w_words)  # read through their addresses during the call (part 6)
    _ = len(laid)
    _ = len(rest.extents)
    _ = len(block.datas)
    return handle


def member_reads_device(target: MemberTarget, held: MemberHeld) raises -> Int:
    """What the call reads on the device, 1 its X, 2 a fit's y beside it, 4 the parts of a sparse keyword array of a fit
    (float32 values, int32 indices and pointers; lane w1090), and the higher bits capi/mojolearn_core_capi.mojo
    `_member_reads_inside` lists: the state's own answer for the
    method's operation. A fit and a partial_fit are asked as the other methods are; every other method that changes its
    state reads X on the host."""
    if (target.kind != MEMBER_METHOD or not held.on_gpu
            or (target.changes and target.op != MEMBER_OP_FIT and target.op != MEMBER_OP_PARTIAL_FIT
                and not member_array_lent_method(held.family, target.flags - 1))):  # (lane w1143: 64, its block's arrays)
        return 0
    return verify_c_member_reads(held.family, held.state, target.op, target.flags - 1)


def _method(target: MemberTarget, keys: List[String], values: List[SchemaValue], g: _Given, rest: CArrayBlock,
            mut scalars: List[Float64], mut held: MemberHeld) raises -> Int:
    var noticed = False
    # (lane w1132d) a prediction given no X, a forecaster's: nothing it is lent says that this session keeps its answer there,
    # so the call says it. The families whose predictions take none alone; two or three compares a call
    var there = (held.answers_there and g.x == 0 and held.on_gpu and (
                 # (lane w1332: a copula's rvs, a transform given no X)
                 (target.op == MEMBER_OP_TRANSFORM and held.family == MEMBER_FAMILY_COPULA) or target.op == MEMBER_OP_PREDICT
                 # (lane w1142: ExponentialSmoothing's too; its family's other kinds have no bit for it and answer as before)
                 and (held.family == MEMBER_FAMILY_FORECAST or held.family == MEMBER_FAMILY_FORECAST_SEQ
                      # (lane w1179: LocalOutlierFactor's kneighbors() of the fitted rows)
                      or held.family == MEMBER_FAMILY_FORECAST_X or held.family == MEMBER_FAMILY_XNEIGHBORS
                      # (lane w1178: a packet tree's levels and nodes, a kriging's estimates on a grid)
                      or held.family == MEMBER_FAMILY_SIGNAL or held.family == MEMBER_FAMILY_GEOSTAT
                      # (and kneighbors() and kneighbors_graph() of the k-NN estimators, queries both)
                      or (held.family == MEMBER_FAMILY_NEIGHBORS and target.flags > 0)
                      # (lane w1395: MCMC's get_samples and get_extra_fields, queries)
                      or (held.family == MEMBER_FAMILY_BAYES and target.flags > 0)
                      # (lane w1332: KernelDensity's and GaussianMixture's sample, queries)
                      or ((held.family == MEMBER_FAMILY_DENSITY or held.family == MEMBER_FAMILY_MIXTURE) and target.flags > 0))))
    var flags = target.flags | _CALL_NOTICES | (_CALL_ANSWERS_THERE if there else 0)
    var handle = verify_c_call_noticed(held.family, held.state, target.op, g.x, g.rows, g.cols, g.x_dtype, g.y, g.y_rows,
                                       g.y_cols, g.y_dtype, g.w, g.w_len, g.w_dtype, keys, values, rest.keys, rest.datas,
                                       rest.ranks, rest.shapes, rest.dtypes, 0, 0, 0, 0, flags, Int(scalars.unsafe_ptr()), noticed)
    _ = len(scalars)  # written through its address during the call (AGENTS.md part 6)
    if noticed:
        verify_c_notices(held.family, held.state, held.texts, held.categories)
    return handle


def member_notices_into(mut held: MemberHeld, mut texts: List[String], mut categories: List[Int]):
    """The warnings a call left, beside those its RESULT holds."""
    for k in range(len(held.texts)):  # small-loop(one call's warnings: none or one)
        texts.append(held.texts[k].copy())
        categories.append(held.categories[k])
    held.texts.clear()
    held.categories.clear()


def _attribute_length(state: Int, name: String) -> SchemaValue:
    """The first extent of a fitted attribute (of a list's first item), 0 where the state has none: what a rule must state
    of an array it reads before it runs. Read once per state."""
    var rows = 0
    try:
        var shown = verify_c_present(state, name)
        var kept = result_at(shown)
        for i in range(len(kept[].arrays)):  # small-loop(the attribute's fields: one, or a list's items)
            if not kept[].arrays[i].name.startswith("@") and kept[].arrays[i].rank > 0:
                rows = kept[].arrays[i].rows
                break
        verify_c_result_free(shown)
    except:
        rows = 0
    return SchemaValue(SCHEMA_VALUE_INT, Float64(rows), Int64(rows), String(""))


def member_attribute_text(state: Int, name: String) raises -> String:
    """The text of a fitted attribute that is one text (an MLP's out_activation_: which function its last layer ends in) or one
    whole number (n_outputs_), "" where the state shows none. Lane w1106i: what a rule must know of a fit before it is bound.
    Read once per state."""
    var text = String("")
    var shown = verify_c_present(state, name)
    var kept = result_at(shown)
    for i in range(len(kept[].arrays)):  # small-loop(the attribute's fields: one)
        if kept[].arrays[i].dtype == RESULT_DTYPE_TEXT and not kept[].arrays[i].name.startswith("@"):
            var one = List[UInt8]()
            for b in range(len(kept[].arrays[i].data)):  # small-loop(one word's bytes)
                if kept[].arrays[i].data[b] == UInt8(0):
                    break
                one.append(kept[].arrays[i].data[b])
            text = String(from_utf8=Span(one))
            break
        if kept[].arrays[i].dtype == MEMBER_I64 and len(kept[].arrays[i].data) == 8:
            for v in fn_lent[DType.int64](Int(kept[].arrays[i].data.unsafe_ptr()), 1):  # admission: one number, once a state
                text = String(Int(v))
            break
    verify_c_result_free(shown)
    return text^


def _kernel_asked(door: Int, state: Int, key: String, which: Int) raises -> SchemaValue:
    """What the kernels' family says of state `state` (autograd/rule_door.mojo RULE_OP_STATE, `which` a RULE_STATE_*): the
    answer's value, its text in `.text` for the two text forms. One question through the door per kernel parameter per
    state (lane w1110; before, a direct call of the family's module)."""
    var ask = RuleAsk(door, String(""))
    ask.state = state
    ask.text = key.copy()
    ask.table = which
    var made = rule_door_call(RULE_OP_STATE, ask^)
    if which == RULE_STATE_KERNEL_HELD:
        return made.value.copy()
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, made.text.copy())


def member_rule_values(mut held: MemberHeld, wanted: List[String], door: Int) raises -> List[SchemaValue]:
    """The state's construction parameters `wanted` ("#name": the length of a fitted attribute; "#over limit name": whether
    every value of one is above the limit; "#text name": the text one shows, lane w1106i), each read from the library once per
    state, and again after a call that may move
    one (autograd/ops_api.mojo `_member_take` then clears those kept). `door` (lane w1110): the rule door's address
    (autograd/function_rules.mojo `fn_rule_door`), through which a kernel's own family answers what its state shows."""
    var found = List[SchemaValue]()
    for k in range(len(wanted)):  # small-loop(a rule's parameters: one or two)
        var at = -1
        for j in range(len(held.param_keys)):  # small-loop(the parameters read before)
            if held.param_keys[j] == wanted[k]:
                at = j
        if at < 0:
            if wanted[k].startswith("#over "):  # lane w899a: a condition on a fitted attribute, 1 or 0
                held.param_values.append(member_all_over(held.state, String(wanted[k][byte=6:])))
            elif wanted[k].startswith("#text "):
                held.param_values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, member_attribute_text(held.state,
                                                                                                    String(wanted[k][byte=6:]))))
            elif wanted[k].startswith("#whole "):  # lane w1106h: a fit's discrete choice, the values of a few whole numbers
                held.param_values.append(member_whole_values(held.state, String(wanted[k][byte=7:])))
            elif wanted[k].startswith("#texts "):  # lane w1106h: the model a search kept for each series, by its name
                held.param_values.append(member_text_values(held.state, String(wanted[k][byte=7:])))
            elif wanted[k] == "#held kernel_":  # lane w1106h: which numbers of a process' fitted kernel the fit moved
                held.param_values.append(_kernel_asked(door, held.state, String(""), RULE_STATE_KERNEL_HELD))
            elif wanted[k].startswith("#"):
                held.param_values.append(_attribute_length(held.state, String(wanted[k][byte=1:])))
            else:
                var value = verify_c_param_value(held.state, wanted[k])
                if value.kind == SCHEMA_VALUE_ESTIMATOR:  # lane w899: a kernel object, as the text a rule is built from
                    value.text = _kernel_asked(door, held.state, wanted[k], RULE_STATE_KERNEL).text.copy()
                elif value.kind == SCHEMA_VALUE_ESTIMATOR_LIST:  # lane w1097: a CompoundKernel's kernels, the same way
                    # (every number is written: kernel_methods/kernel_text.mojo `_object_text`, by the family's rows)
                    value.text = _kernel_asked(door, held.state, wanted[k], RULE_STATE_KERNEL_LIST).text.copy()
                held.param_values.append(value^)
            held.param_keys.append(wanted[k].copy())
            at = len(held.param_keys) - 1
        found.append(held.param_values[at].copy())
    return found^


def member_class_refusal(who: String, made_by: String) -> String:
    """The refusal of a "@state" of another class than the node's path names."""
    return ("TypeError: Session.function: " + who + ": \"@state\" is the state '" + made_by + "' answered, of another "
        + "class")


def member_state_refusal(who: String, moved: Bool) -> String:
    """The refusal of a "@state" that names no state."""
    if moved:
        return ("ValueError: Session.function: " + who + ": this state was changed by a later fit or partial_fit, or by "
            + "another method that changes it, which answered, last, the state to use from there on")
    return ("ValueError: Session.function: " + who + ": \"@state\" names a tensor that is not the state an estimator node "
        + "of the current graph answered (a state ends with its graph: Session.function_value(state) saves it)")
