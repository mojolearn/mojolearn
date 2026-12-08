# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BAYES SCHEMA'S KINDS, WORD LAYOUTS AND PROGRAM HOOK (lane N-MIXBAYES, pass 3, 2026-12-06; C_LIBRARY_PASS3_SPEC.md
5.1 BAYES, family 49; docs/plans/SCHEMA_READER_SPEC.md C16).

THE KINDS of family 49 (core/schema/bayes.json): 0 MCMC (the fitted member: `run` is its fit); the SPECIFICATIONS
(role "spec": made by name, never fitted, passed as an ESTIMATOR value): the targets 1 MultivariateNormalModel,
2 LinearRegressionModel, 3 LogisticRegressionModel, 4 HierarchicalNormalModel, 5 UserModel (the model codes of
bayes/models.mojo MODEL_* and bayes/usermodel_body.mojo MODEL_USER: kind = model code), and the samplers
6 RandomWalkMetropolis, 7 HMC, 8 NUTS (kind = 5 + bayes/samplers.mojo ALGO_*).

THE WORDS (NEW words; an array is three words, given (0: None), element count, columns (0: a vector), its float64
values after the head in parameter order; a nested specification is its word count, its words after the head):
  MCMC            [0, sampler's count, num_warmup, num_samples, num_chains, thinning, chain_method]   head 7
  Multivariate..  [1, loc (3), covariance_matrix (3)]                                                   head 7
  LinearRegr..    [2, X (3), y (3), fit_intercept, prior_scale, intercept_scale, sigma_scale]           head 11
  LogisticRegr..  [3, X (3), y (3), fit_intercept, prior_scale, intercept_scale]                        head 10
  Hierarchical..  [4, y (3), sigma (3), mu_scale, tau_scale]                                            head 9
  UserModel       [5, the plan's float32 word count], then the plan packed two float32 per word        head 2
  RandomWalk..    [6, model's count, scale]                                                             head 3
  HMC             [7, model's count, step_size, adapt_step_size, adapt_mass_matrix, dense_mass,
                   target_accept_prob, trajectory_length, num_steps given, num_steps]                   head 10
  NUTS            [8, model's count, step_size, adapt_step_size, adapt_mass_matrix, dense_mass,
                   target_accept_prob, max_tree_depth]                                                  head 8

`bayes_program_hook`: UserModel's `program`, the path of a saved mojolearn.ops Program, lowered once by the core's
own lowering (usermodel/lower.mojo `um_lower_file`, the body the door's `usermodel_plan` calls:
bindings/usermodel_unpack.mojo:60-65) and its plan packed after the head (core/cluster_member_words.mojo
`member_words_append_f32`); a lowering refusal is the lowering's own words. The record tuple (int_words,
float_words, parameters) is program None with the three C-only params program_int_words / program_float_words /
program_parameters (lane parity-large-b; no adapter sends this form since PW-3 was withdrawn), or a TREE value (core/
member_param_tree.mojo's C form of a nested value; lane parity-large-a), each lowered by `um_lower_record` as the
door's tuple branch (bindings/usermodel_unpack.mojo:72-80). Any other value: the door's TypeError (:91-92).

`bayes_extra_fields_hook` (audit-p3-n-mixbayes: the lane refused a non-empty extra_fields): MCMC.run's
`extra_fields`, the door's admission (bindings/bayes_mcmc_door.mojo:404-413, Python's len() and item reads) packed
as one option word, the bit mask BAYES_EXTRA_* of the named fields; get_extra_fields answers 'diverging' and the
named ones (:568-592). `bayes_var_names_hook`: MCMC.summary's `var_names` (bindings/bayes_diag_door.mojo:214-224
`_names`: Python's list() of it, each a key of the samples) packed as one option word, the bit mask of the site
blocks named (BAYES_SITE_NAMES order), 0 for None (every site the target has).

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). Python-free; once per construction and per fit stage (the program file is read at each
reading: the staged pack, then MCMC.run's nested fit-stage check, as Python lowers it at each run), and once per
run / summary call for the two keyword hooks. Serial by nature (a handful of names).
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT,
    SCHEMA_VALUE_NONE,
)
from core.member_schema_text import schema_word_put, schema_hook_refuse
from core.cluster_member_words import member_words_append_f32
from core.member_lent import lent_len, lent_f64_ptr
from usermodel.lower import um_lower_file, um_lower_record

#: The kinds of family 49 (module note).
comptime BAYES_KIND_MCMC = 0
comptime BAYES_SPEC_MVN = 1
comptime BAYES_SPEC_LINREG = 2
comptime BAYES_SPEC_LOGREG = 3
comptime BAYES_SPEC_HIER = 4
comptime BAYES_SPEC_USER = 5
comptime BAYES_SPEC_RWM = 6
comptime BAYES_SPEC_HMC = 7
comptime BAYES_SPEC_NUTS = 8
comptime BAYES_KIND_COUNT = 9
#: a sampler kind's ALGO_* (bayes/samplers.mojo): kind - BAYES_SAMPLER_SHIFT
comptime BAYES_SAMPLER_SHIFT = 5
#: the heads (module note)
comptime BAYES_MCMC_HEAD = 7
comptime BAYES_MVN_HEAD = 7
comptime BAYES_LINREG_HEAD = 11
comptime BAYES_LOGREG_HEAD = 10
comptime BAYES_HIER_HEAD = 9
comptime BAYES_USER_HEAD = 2
comptime BAYES_RWM_HEAD = 3
comptime BAYES_HMC_HEAD = 10
comptime BAYES_NUTS_HEAD = 8
#: the door's refusal of a program value that is neither a path nor a record (bindings/usermodel_unpack.mojo:91-92)
comptime BAYES_PROGRAM_KIND_TEXT = "TypeError: UserModel: the program must be the path of a saved mojolearn.ops Program or the record tuple (int_words, float_words, parameters)"


def bayes_is_spec(kind: Int) -> Bool:
    """A specification kind of family 49 (1-8)."""
    return kind >= BAYES_SPEC_MVN and kind <= BAYES_SPEC_NUTS


def bayes_is_model(kind: Int) -> Bool:
    """A target specification (1-5)."""
    return kind >= BAYES_SPEC_MVN and kind <= BAYES_SPEC_USER


def bayes_is_sampler(kind: Int) -> Bool:
    """A sampler specification (6-8)."""
    return kind >= BAYES_SPEC_RWM and kind <= BAYES_SPEC_NUTS


def bayes_head(kind: Int) -> Int:
    """The NEW words of `kind` before its tails (module note); -1 for no kind of the family."""
    if kind == BAYES_KIND_MCMC:
        return BAYES_MCMC_HEAD
    if kind == BAYES_SPEC_MVN:
        return BAYES_MVN_HEAD
    if kind == BAYES_SPEC_LINREG:
        return BAYES_LINREG_HEAD
    if kind == BAYES_SPEC_LOGREG:
        return BAYES_LOGREG_HEAD
    if kind == BAYES_SPEC_HIER:
        return BAYES_HIER_HEAD
    if kind == BAYES_SPEC_USER:
        return BAYES_USER_HEAD
    if kind == BAYES_SPEC_RWM:
        return BAYES_RWM_HEAD
    if kind == BAYES_SPEC_HMC:
        return BAYES_HMC_HEAD
    if kind == BAYES_SPEC_NUTS:
        return BAYES_NUTS_HEAD
    return -1


#: the record tuple's three parts as UserModel's C-only params (lane parity-large-b, parity-main G12 OPEN-LARGE)
comptime BAYES_RECORD_INT_WORDS = "program_int_words"
comptime BAYES_RECORD_FLOAT_WORDS = "program_float_words"
comptime BAYES_RECORD_PARAMETERS = "program_parameters"


def _param_at(e: SchemaEstimator, name: StaticString) -> Int:
    """The index of `e`'s param `name`, -1 none. Once per reading (a handful of params)."""
    for j in range(len(e.params)):  # small-loop(the specification's params: five)
        if e.params[j].name == String(name):
            return j
    return -1


def _record_given(finals: List[SchemaValue], j: Int) -> Bool:
    return j >= 0 and j < len(finals) and finals[j].kind != SCHEMA_VALUE_NONE


def _record_f32(value: SchemaValue) -> List[Float32]:
    """A record part's float32 words (the door's `_words_f32`, `admitted_typed_c(..., "<f4")`): each element of the
    NUMBERS / ARRAY value (lent or owned; a float32 value's float64 view is exact, so the words come back bit for
    bit). Once per reading."""
    var n = lent_len(value)
    var src = lent_f64_ptr(value)
    var out = List[Float32](capacity=max(n, 1))
    for k in range(n):  # admission: the record's words, once per reading (the door's one copy)
        out.append(Float32(src[k]))
    return out^


def _record_i64(value: SchemaValue) -> List[Int64]:
    """The record's int_words (the door's `_words_i64`, "<i8"): the exact int64 elements of an INTEGERS value, else
    each float64 element truncated as numpy's astype. Once per reading."""
    if len(value.exact) > 0:
        return value.exact.copy()
    var n = lent_len(value)
    var src = lent_f64_ptr(value)
    var out = List[Int64](capacity=max(n, 1))
    for k in range(n):  # admission: the record's int words, once per reading
        out.append(Int64(Int(src[k])))
    return out^


def _plan_put(p_index: Int, plan: List[Float32], mut words: List[Float64]):
    """Word `p_index` the plan's float32 word count, the plan packed after the head (module note)."""
    schema_word_put(words, p_index, Float64(len(plan)))
    while len(words) < BAYES_USER_HEAD:  # small-loop(the head words before the plan, once)
        words.append(0.0)
    member_words_append_f32(words, Int(plan.unsafe_ptr()), len(plan))


def bayes_program_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                       validate: Bool) raises:
    """UserModel `program` (module note): word `index` the plan's float32 word count, the plan packed after the
    head. The program is a saved file's path (TEXT), or None with the RECORD given as the three C-only params
    `program_int_words`, `program_float_words`, `program_parameters` (Python's record tuple (int_words, float_words,
    parameters), lowered by `um_lower_record` as origin/main bindings/usermodel_unpack.mojo:72-80 did)."""
    ref p = e.params[at]
    ref value = finals[at]
    var ji = _param_at(e, BAYES_RECORD_INT_WORDS)
    var jf = _param_at(e, BAYES_RECORD_FLOAT_WORDS)
    var jp = _param_at(e, BAYES_RECORD_PARAMETERS)
    var parts = Int(_record_given(finals, ji)) + Int(_record_given(finals, jf)) + Int(_record_given(finals, jp))
    if value.kind == SCHEMA_VALUE_TEXT:
        if parts > 0:
            _ = schema_hook_refuse(validate, "TypeError: UserModel: the program is the path of a saved program or the "
                + "record (int_words, float_words, parameters), not both")
            return
        var plan = List[Float32]()
        try:
            plan = um_lower_file(value.text)
        except error:
            _ = schema_hook_refuse(validate, String(error))
            return
        _plan_put(p.index, plan, words)
        _ = len(plan)  # read through its address above
        return
    if value.kind == SCHEMA_VALUE_NONE and parts > 0:
        if parts != 3:
            # the door's words for a record that is not the three parts (bindings/usermodel_unpack.mojo:72-73)
            _ = schema_hook_refuse(validate, "TypeError: UserModel: a program record is the tuple (int_words, "
                + "float_words, parameters)")
            return
        var xi = _record_i64(finals[ji])
        var xf = _record_f32(finals[jf])
        var params = _record_f32(finals[jp])
        var plan = List[Float32]()
        try:
            plan = um_lower_record(xi, xf, params, "UserModel: the program record")
        except error:
            _ = schema_hook_refuse(validate, String(error))
            return
        _plan_put(p.index, plan, words)
        _ = len(plan)  # read through its address above
        return
    if value.kind == _TREE_VALUE:
        # THE RECORD TUPLE (lane parity-large-a, G04; origin/main bindings/usermodel_unpack.mojo:72-80): the caller's
        # (int_words, float_words, parameters) laid out as one TREE value (core/member_param_tree.mojo's form), each
        # element's numbers flattened in order as the door's `_words_i64` / `_words_f32`, lowered by the core's own
        # `um_lower_record`; its plan packed as a path's
        var record_plan = List[Float32]()
        try:
            record_plan = bayes_program_record_plan(value, e.name)
        except error:
            _ = schema_hook_refuse(validate, String(error))
            return
        schema_word_put(words, p.index, Float64(len(record_plan)))
        while len(words) < BAYES_USER_HEAD:  # small-loop(the head words before the plan, once)
            words.append(0.0)
        member_words_append_f32(words, Int(record_plan.unsafe_ptr()), len(record_plan))
        _ = len(record_plan)  # read through its address above
        return
    if value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY:
        # one flat array is no record: the record is the 3-tuple, a TREE value (above)
        _ = schema_hook_refuse(validate, "TypeError: " + e.name + ": a program record is the tuple (int_words, "
            + "float_words, parameters)")
        return
    _ = schema_hook_refuse(validate, String(BAYES_PROGRAM_KIND_TEXT))


#: core/member_param_tree.mojo's TREE value and container node kinds (restated: this hook module must not import the
#: tree module, which imports the host door, which reaches the hook table)
comptime _TREE_VALUE = 16
comptime _TREE_LIST = 20
comptime _TREE_TUPLE = 21
comptime _TREE_DICT = 22
comptime _NODE_INT = 0
comptime _NODE_FLOAT = 1
comptime _NODE_BOOL = 2


def _node_kind(value: SchemaValue, j: Int) -> Int:
    return Int(value.exact[2 * j]) & 255


def _node_count(value: SchemaValue, j: Int) -> Int:
    return Int(value.exact[2 * j]) >> 8


def _subtree_end(value: SchemaValue, j: Int) raises -> Int:
    """The node after node j's subtree (core/member_param_tree.mojo `tree_end`'s count of owed children)."""
    var n = len(value.numbers)
    var owed = 1
    var at = j
    while owed > 0:  # small-loop(the nodes of one element of the record)
        if at >= n:
            raise Error("ValueError: mojolearn core C API: a TREE value's node " + String(j) + " has more children "
                + "than its " + String(n) + " nodes hold")
        owed -= 1
        var kind = _node_kind(value, at)
        var count = _node_count(value, at)
        if count < 0:
            raise Error("ValueError: mojolearn core C API: a TREE value's node " + String(at) + " has a negative count")
        if kind == _TREE_DICT:
            owed += 2 * count
        elif kind == _TREE_LIST or kind == _TREE_TUPLE:
            owed += count
        at += 1
    return at


def _record_numbers(value: SchemaValue, j: Int, who: String, name: String, mut ints: List[Int64],
                    mut floats: List[Float32], as_int: Bool) raises -> Int:
    """Element `j` of the record (a number, or lists / tuples of numbers at any depth: the door's array admission
    flattens it in C order) as int64 (`as_int`) or float32 words; returns the node after it. Once per lowering."""
    var end = _subtree_end(value, j)
    for at in range(j, end):  # small-loop(the nodes of one element of the record, once per lowering)
        var kind = _node_kind(value, at)
        if kind == _TREE_LIST or kind == _TREE_TUPLE:
            continue
        var v: Float64
        if kind == _NODE_INT:
            if as_int:
                ints.append(value.exact[2 * at + 1])
                continue
            v = Float64(Int(value.exact[2 * at + 1]))
        elif kind == _NODE_FLOAT or kind == _NODE_BOOL:
            v = value.numbers[at]
        else:
            raise Error("TypeError: " + who + ": the program record's " + name + " must be numbers (a list or tuple of "
                + "numbers; an array reaches the core as its numbers)")
        if as_int:
            if v != v or v - v != 0.0 or v >= 9.2e18 or v <= -9.2e18:
                raise Error("ValueError: " + who + ": the program record's " + name + " holds " + String(v)
                    + ", which is no int64 word")
            ints.append(Int64(Int(v)))
        else:
            floats.append(Float32(v))
    return end


def bayes_program_record_plan(value: SchemaValue, who: String) raises -> List[Float32]:
    """The plan of a program record tuple given as a TREE (the door's `usermodel_plan` tuple branch, :72-80)."""
    var n = len(value.numbers)
    if n == 0 or len(value.exact) != 2 * n or _node_kind(value, 0) != _TREE_TUPLE or _node_count(value, 0) != 3:
        raise Error("TypeError: " + who + ": a program record is the tuple (int_words, float_words, parameters)")
    var xi = List[Int64]()
    var xf = List[Float32]()
    var params = List[Float32]()
    var unused_f = List[Float32]()
    var unused_i = List[Int64]()
    var at = _record_numbers(value, 1, who, "int_words", xi, unused_f, True)
    at = _record_numbers(value, at, who, "float_words", unused_i, xf, False)
    _ = _record_numbers(value, at, who, "parameters", unused_i, params, False)
    return um_lower_record(xi, xf, params, who + ": the program record")


def bayes_param_names_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                           validate: Bool) raises:
    """UserModel `param_names` (stage fit: the door reads it at MCMC.run, bindings/bayes_usermodel_door.mojo:25-52):
    None is served (theta for one input, else theta_0 .. theta_3); ONE str is the door's TypeError (:37-38); a list
    of names is refused with its owed work. Packs nothing. A number was refused by its kind text (Python's len())."""
    ref value = finals[at]
    _ = e
    _ = words
    if value.kind == SCHEMA_VALUE_NONE:
        return
    if value.kind == SCHEMA_VALUE_TEXT and len(value.texts) == 0:
        _ = schema_hook_refuse(validate, "TypeError: UserModel: param_names must be a sequence of names, one per "
            + "program input")
        return
    _ = schema_hook_refuse(validate, "NotImplementedError: mojolearn core C API: UserModel: param_names is not served "
        + "yet (owed: RESULT fields named by the state: core/member_host_door.mojo `member_host_call` names each RESULT "
        + "field from the schema's out_names, so get_samples and summary need the field names read from the member "
        + "for a UserModel target, with the door's checks of the names, bindings/bayes_usermodel_door.mojo:39-51); the "
        + "samples are named theta (one input) or theta_0 .. theta_3")


#: The site names of the samples, by FAMILY block (bayes/bayes_member.mojo BAYES_B_X .. BAYES_B_THETA0 + 3): the
#: door's `_site_name` (bindings/bayes_mcmc_door.mojo:72-87) and a UserModel's default names
#: (bindings/bayes_usermodel_door.mojo:30-36)
comptime BAYES_SITE_COUNT = 12


def bayes_site_name(block: Int) -> String:
    """The sample name of site block `block` (0 .. BAYES_SITE_COUNT - 1)."""
    if block == 0:
        return String("x")
    if block == 1:
        return String("coef")
    if block == 2:
        return String("intercept")
    if block == 3:
        return String("sigma")
    if block == 4:
        return String("mu")
    if block == 5:
        return String("tau")
    if block == 6:
        return String("theta")
    if block == 7:
        return String("eta")
    return String("theta_") + String(block - 8)


#: The extra fields, as bits of run's option word (the door's EF_* then EI_* names, bindings/bayes_mcmc_door.mojo
#: `_extra_name`: accept_prob, potential_energy, diverging, num_steps, tree_depth)
comptime BAYES_EXTRA_ACCEPT = 1
comptime BAYES_EXTRA_ENERGY = 2
comptime BAYES_EXTRA_DIVERGING = 4
comptime BAYES_EXTRA_STEPS = 8
comptime BAYES_EXTRA_DEPTH = 16
comptime BAYES_EXTRA_FIELDS_TEXT = "; the fields are accept_prob, potential_energy, diverging, num_steps and tree_depth"


def _extra_bit(name: String) -> Int:
    if name == "accept_prob":
        return BAYES_EXTRA_ACCEPT
    if name == "potential_energy":
        return BAYES_EXTRA_ENERGY
    if name == "diverging":
        return BAYES_EXTRA_DIVERGING
    if name == "num_steps":
        return BAYES_EXTRA_STEPS
    if name == "tree_depth":
        return BAYES_EXTRA_DEPTH
    return 0


def _number_str(x: Float64) -> String:
    """Python's str() of a number element (an integral float64 view shown as an int: the C value does not keep
    int against float for a list element; a doubt of the audit)."""
    if x == x and x == Float64(Int(x)) and x < 9.0e15 and x > -9.0e15:
        return String(Int(x))
    return String(x)


def _names_of(value: SchemaValue) -> List[String]:
    """Python's list() of a value whose items are read as names: a TEXTS list its items, ONE str its characters, a
    dict its text keys (an empty list for an empty one); a list of numbers its elements' str() (none is a name)."""
    var names = List[String]()
    if value.kind == SCHEMA_VALUE_TEXT:
        if len(value.texts) > 0:
            for i in range(len(value.texts)):  # small-loop(the names given, once per call)
                names.append(value.texts[i].copy())
        else:
            for cp in value.text.codepoints():  # small-loop(the characters of one str: Python's list(str))
                names.append(chr(Int(cp)))
    elif value.kind == SCHEMA_VALUE_DICT:
        for i in range(len(value.keys)):  # small-loop(the keys of one dict, once per call)
            names.append(value.keys[i].copy())
        if len(value.keys) == 0:
            for i in range(len(value.numbers) // 2):  # small-loop(a dict's numeric keys: the first half)
                names.append(_number_str(value.numbers[i]))
    elif value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY:
        for i in range(len(value.numbers)):  # small-loop(the elements given, once per call)
            names.append(_number_str(value.numbers[i]))
    return names^


def bayes_extra_fields_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                            validate: Bool) raises:
    """MCMC.run `extra_fields` (module note): the door's loop over len(fields), each item's str a field name
    (bindings/bayes_mcmc_door.mojo:404-413: a non-str item is '' and refused with its str()), packed as the bit mask
    at option word `index`. None, a number or a bool: Python's len() refusal (the kind texts, before this hook)."""
    ref p = e.params[at]
    ref value = finals[at]
    var mask = 0
    if value.kind == SCHEMA_VALUE_DICT and (len(value.keys) > 0 or len(value.numbers) > 0):
        # the door indexes the value: fields[0] of a dict is a key lookup (Python's KeyError, unless 0 is a key)
        if schema_hook_refuse(validate, "KeyError: 0"):
            return
    elif value.kind != SCHEMA_VALUE_NONE and value.kind != SCHEMA_VALUE_DICT:
        var names = _names_of(value)
        for i in range(len(names)):  # small-loop(the fields named, once per run)
            var bit = _extra_bit(names[i])
            # a str item names a field; any other item is '' in the door (its `_text`) and refused with its str()
            if bit == 0 or value.kind != SCHEMA_VALUE_TEXT:
                if schema_hook_refuse(validate, "ValueError: MCMC.run: unknown extra field " + names[i]
                                      + BAYES_EXTRA_FIELDS_TEXT):
                    return
            mask |= bit
    schema_word_put(words, p.index, Float64(mask))


def bayes_var_names_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                         validate: Bool) raises:
    """MCMC.summary `var_names` (module note): None packs 0 (every site); else Python's list() of it, each name the
    bit of its site block (a name that is no site of any target is refused here in the door's words; one the
    target has not is refused by the member at the call, with the same words)."""
    ref p = e.params[at]
    ref value = finals[at]
    var mask = 0
    if value.kind != SCHEMA_VALUE_NONE:
        var names = _names_of(value)
        for i in range(len(names)):  # small-loop(the names given, once per call)
            var found = -1
            for b in range(BAYES_SITE_COUNT):  # small-loop(the twelve site names)
                if bayes_site_name(b) == names[i]:
                    found = b
            if found < 0 or (value.kind != SCHEMA_VALUE_TEXT and value.kind != SCHEMA_VALUE_DICT):
                if schema_hook_refuse(validate, "ValueError: mojolearn.bayes.summary: var_names names " + names[i]
                                      + ", which is not in the data"):
                    return
                continue
            mask |= 1 << found
        if mask == 0 and len(names) == 0:
            mask = 1 << BAYES_SITE_COUNT  # an empty list: no site (Python's summary of no keys is {})
    schema_word_put(words, p.index, Float64(mask))
