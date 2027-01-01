# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BAYES SCHEMA'S KINDS, WORD LAYOUTS AND PROGRAM HOOK (lane N-MIXBAYES, pass 3, 2026-12-06; C_LIBRARY_PASS3_SPEC.md
5.1 BAYES, family 49; docs/plans/SCHEMA_READER_SPEC.md C16).

THE KINDS of family 49 (core/schema/bayes.json): 0 MCMC (the fitted member: `run` is its fit); the SPECIFICATIONS
(role "spec": made by name, never fitted, passed as an ESTIMATOR value): the targets 1 MultivariateNormalModel,
2 LinearRegressionModel, 3 LogisticRegressionModel, 4 HierarchicalNormalModel, 5 UserModel (the model codes of
bayes/models.mojo MODEL_* and bayes/usermodel_body.mojo MODEL_USER: kind = model code), and the samplers
6 RandomWalkMetropolis, 7 HMC, 8 NUTS, 9 MALA, 10 SliceSampler, 11 EllipticalSliceSampler, 12 Gibbs, 13 SGLD, 14 SGHMC,
15 ParallelTempering (kind = 5 + bayes/samplers.mojo ALGO_*).

THE WORDS (NEW words; an array is three words, given (0: None), element count, columns (0: a vector), its float64
values after the head in parameter order; a nested specification is its word count, its words after the head):
  MCMC            [0, sampler's count, num_warmup, num_samples, num_chains, thinning, chain_method]   head 7
  Multivariate..  [1, loc (3), covariance_matrix (3)]                                                   head 7
  LinearRegr..    [2, X (3), y (3), fit_intercept, prior_scale, intercept_scale, sigma_scale]           head 11
  LogisticRegr..  [3, X (3), y (3), fit_intercept, prior_scale, intercept_scale]                        head 10
  Hierarchical..  [4, y (3), sigma (3), mu_scale, tau_scale]                                            head 9
  UserModel       [5, the plan's float32 word count], then the plan packed two float32 per word        head 2
                  (a UserObjective's, the same kind: then a count and pairs, `_plan_put`, and the program's record,
                  `_lowered`)
  RandomWalk..    [6, model's count, scale, adapt_scale, target_accept_prob]                            head 5
  HMC             [7, model's count, step_size, adapt_step_size, adapt_mass_matrix, dense_mass,
                   target_accept_prob, trajectory_length, num_steps given, num_steps]                   head 10
  NUTS            [8, model's count, step_size, adapt_step_size, adapt_mass_matrix, dense_mass,
                   target_accept_prob, max_tree_depth]                                                  head 8
  MALA            [9, model's count, step_size, adapt_step_size, adapt_mass_matrix, dense_mass,
                   target_accept_prob]                                                                  head 7
  SliceSampler    [10, model's count, step_size, max_steps_out]                                         head 4
  Elliptical..    [11, model's count, mean (3), cov (3)]                                                head 8
  Gibbs           [12, model's count, step_size, max_steps_out, scale, site_kernels (its hook)]         head 6
  SGLD            [13, model's count, step_size, batch_size given, batch_size, step_size_decay,
                   step_size_offset, temperature]                                                       head 8
  SGHMC           [14, SGLD's words 1 to 7, num_integration_steps, alpha, beta]                         head 11
  ParallelTemp..  [15, model's count, scale, inverse_temperatures (3)]                                  head 6
A sampler's words after its head are its model's, then its own arrays' values (the order of its parameters).

`bayes_site_kernels_hook`: Gibbs' `site_kernels` packed as one word: 0 for None; else for the target's block t
(bayes/models.mojo `model_blocks`) its kernel's code plus 1 (BAYES_SITE_KERNELS: 1 conjugate, 2 slice, 3 random_walk)
times 8^t, and BAYES_EVERY_SITE added where one str named the kernel of every block.

`bayes_program_hook`: UserModel's `program`, the path of a saved mojolearn.ops Program, lowered once by the core's
own lowering (usermodel/lower.mojo `um_lower_file`, the body the door's `usermodel_plan` calls:
bindings/usermodel_unpack.mojo:60-65) and its plan packed after the head (core/cluster_member_words.mojo
`member_words_append_f32`); a lowering refusal is the lowering's own words. The record tuple (int_words,
float_words, parameters) is a TREE value (core/member_param_tree.mojo's C form of a nested value; lane
parity-large-a), lowered by `um_lower_record` as the door's tuple branch (bindings/usermodel_unpack.mojo:72-80). Any
other value: the door's TypeError (:91-92).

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
from core.cluster_member_words import member_words_append_f32, member_words_f32_slots, member_words_take_f32
from core.cluster_member_words import member_words_byte_slots  # lane wiring-rows (G12 W7): the names' byte words
from std.memory import bitcast, unsafe_memcpy
from autograd.program_literals import ProgramLiterals
from usermodel.lower import UmRecord, um_derived_record, um_plan_header, um_record_value
from usermodel.words import UH_CONST, UH_NCONST, UH_NIN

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
comptime BAYES_SPEC_MALA = 9
comptime BAYES_SPEC_SLICE = 10
comptime BAYES_SPEC_ELLIPTICAL = 11
comptime BAYES_SPEC_GIBBS = 12
comptime BAYES_SPEC_SGLD = 13
comptime BAYES_SPEC_SGHMC = 14
comptime BAYES_SPEC_TEMPERING = 15
comptime BAYES_KIND_COUNT = 16
#: a sampler kind's ALGO_* (bayes/samplers.mojo): kind - BAYES_SAMPLER_SHIFT
comptime BAYES_SAMPLER_SHIFT = 5
#: the heads (module note)
comptime BAYES_MCMC_HEAD = 7
comptime BAYES_MVN_HEAD = 7
comptime BAYES_LINREG_HEAD = 11
comptime BAYES_LOGREG_HEAD = 10
comptime BAYES_HIER_HEAD = 9
comptime BAYES_USER_HEAD = 2
comptime BAYES_RWM_HEAD = 5
comptime BAYES_HMC_HEAD = 10
comptime BAYES_NUTS_HEAD = 8
comptime BAYES_MALA_HEAD = 7
comptime BAYES_SLICE_HEAD = 4
comptime BAYES_ELLIPTICAL_HEAD = 8
comptime BAYES_GIBBS_HEAD = 6
comptime BAYES_SGLD_HEAD = 8
comptime BAYES_SGHMC_HEAD = 11
comptime BAYES_TEMPERING_HEAD = 6
#: `site_kernels` as one word (module note)
comptime BAYES_EVERY_SITE = 4096
#: the door's refusal of a program value that is neither a path nor a record (bindings/usermodel_unpack.mojo:91-92)
comptime BAYES_PROGRAM_KIND_TEXT = "TypeError: UserModel: the program must be the path of a saved mojolearn.ops Program or the record tuple (int_words, float_words, parameters)"


def bayes_is_spec(kind: Int) -> Bool:
    """A specification kind of family 49 (1-15)."""
    return kind >= BAYES_SPEC_MVN and kind < BAYES_KIND_COUNT


def bayes_is_model(kind: Int) -> Bool:
    """A target specification (1-5)."""
    return kind >= BAYES_SPEC_MVN and kind <= BAYES_SPEC_USER


def bayes_is_sampler(kind: Int) -> Bool:
    """A sampler specification (6-15)."""
    return kind >= BAYES_SPEC_RWM and kind < BAYES_KIND_COUNT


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
    if kind == BAYES_SPEC_MALA:
        return BAYES_MALA_HEAD
    if kind == BAYES_SPEC_SLICE:
        return BAYES_SLICE_HEAD
    if kind == BAYES_SPEC_ELLIPTICAL:
        return BAYES_ELLIPTICAL_HEAD
    if kind == BAYES_SPEC_GIBBS:
        return BAYES_GIBBS_HEAD
    if kind == BAYES_SPEC_SGLD:
        return BAYES_SGLD_HEAD
    if kind == BAYES_SPEC_SGHMC:
        return BAYES_SGHMC_HEAD
    if kind == BAYES_SPEC_TEMPERING:
        return BAYES_TEMPERING_HEAD
    return -1


# (Deleted, lane parity-wiring round 2: the record as three C-only params program_int_words / program_float_words /
# program_parameters (lane parity-large-b, PW-3 withdrawn by the orchestrator): the record has ONE form, the TREE value
# below. Recoverable at 79292c5c03.)


def _plan_put(p_index: Int, plan: List[Float32], wide: ProgramLiterals, objective: Bool, mut words: List[Float64]):
    """Word `p_index` the plan's float32 word count, the plan packed after the head (module note). `objective`: a
    UserObjective's, which a 64-bit evaluation may read (optimize/quad_fn_entry.mojo): behind the plan the count of the
    words float32 rounded, then the place and the number of each (usermodel/lower.mojo `um_lower_record_wide`)."""
    schema_word_put(words, p_index, Float64(len(plan)))
    while len(words) < BAYES_USER_HEAD:  # small-loop(the head words before the plan, once)
        words.append(0.0)
    member_words_append_f32(words, Int(plan.unsafe_ptr()), len(plan))
    if not objective:
        return
    words.append(Float64(len(wide.at)))
    for k in range(len(wide.at)):  # admission: the numbers float32 rounded, once per construction
        words.append(Float64(wide.at[k]))
        words.append(wide.value[k])


def _lowered(record: UmRecord, objective: Bool, mut wide: ProgramLiterals, mut kept: List[Float64]) raises -> List[Float32]:
    """The plan of a program read once, and for an `objective` in `kept` what its state holds behind the plan's words (audit
    w865), so that a call which lowers the program at lengths of its own (scipy.ndimage.labeled_comprehension) reads no file:
    how many integers, floats, parameter words and given numbers the record has, the integers as their bits, the floats, then
    the place and the number of each given one. The parameters' words are not repeated: they are the plan's first constants
    (usermodel/lower.mojo). Once per construction."""
    if objective:
        kept.append(Float64(len(record.ints)))
        kept.append(Float64(len(record.floats)))
        kept.append(Float64(len(record.params)))
        kept.append(Float64(len(record.given.at)))
        for k in range(len(record.ints)):  # admission: the program's nodes
            kept.append(bitcast[DType.float64](record.ints[k]))
        for k in range(len(record.floats)):  # small-loop(the program's float arguments)
            kept.append(Float64(record.floats[k]))
        for k in range(len(record.given.at)):  # small-loop(the same)
            kept.append(Float64(record.given.at[k]))
            kept.append(record.given.value[k])
    return record.lowered(List[Int](), wide)


def _record_at(words: List[Float64]) -> Int:
    """Where the record begins in a UserObjective's words, behind the plan and the numbers float32 rounded; -1: it packed no
    program."""
    var count = Int(words[1]) if len(words) > 1 else 0
    var at = BAYES_USER_HEAD + member_words_f32_slots(count)
    if count < 1 or len(words) <= at:
        return -1
    at += 1 + 2 * Int(words[at])
    return at if len(words) >= at + 4 else -1


def bayes_program_is_kept(words: List[Float64]) -> Bool:
    """Whether a UserObjective's words hold its program's record."""
    return _record_at(words) >= 0


def bayes_program_kept(words: List[Float64], var what: String) raises -> UmRecord:
    """The record of a UserObjective's program out of its words (`_lowered`); `what` names it in a refusal."""
    var at = _record_at(words)
    var n_ints = Int(words[at])
    var n_floats = Int(words[at + 1])
    var n_given = Int(words[at + 3])
    var plan = member_words_take_f32(Int(words.unsafe_ptr()), BAYES_USER_HEAD, Int(words[1]))
    var first = um_plan_header(plan, UH_CONST)
    var n_params = min(Int(words[at + 2]), um_plan_header(plan, UH_NCONST))  # (a program without any may hold one unused word)
    at += 4
    if len(words) < at + n_ints + n_floats + 2 * n_given:
        raise Error("RuntimeError: " + what + ": its UserObjective holds a damaged record")
    var ints = List[Int64](capacity=n_ints)
    for k in range(n_ints):  # admission: the program's nodes
        ints.append(bitcast[DType.int64](words[at + k]))
    at += n_ints
    var floats = List[Float32](capacity=n_floats)
    for k in range(n_floats):  # small-loop(the program's float arguments)
        floats.append(Float32(words[at + k]))
    at += n_floats
    var given = ProgramLiterals()
    for k in range(n_given):  # small-loop(the same)
        given.at.append(Int(words[at + 2 * k]))
        given.value.append(words[at + 2 * k + 1])
    var params = List[Float32](capacity=n_params)
    params.extend(Span(plan)[first : first + n_params])
    return UmRecord(ints^, floats^, params^, given^, what^)


def _too_many_sites(e: SchemaEstimator, plan: List[Float32], validate: Bool) raises -> Bool:
    """True, refused, when a UserModel's program has more inputs than the sampler has site arrays (four: bayes/
    usermodel_body.mojo `user_constrain`). A UserObjective's inputs are one vector of variables: any number of them
    (lane w730a: the lowering's own limit of four left with its fixed header slots)."""
    if e.name != "UserModel" or um_plan_header(plan, UH_NIN) <= 4:
        return False
    _ = schema_hook_refuse(validate, "ValueError: UserModel: the program has "
        + String(um_plan_header(plan, UH_NIN)) + " inputs; a UserModel has 1 to 4 (its named sites): give the "
        + "parameters as fewer, longer vectors")
    return True


def bayes_program_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                       validate: Bool) raises:
    """UserModel `program` (module note): word `index` the plan's float32 word count, the plan packed after the
    head. The program is a saved file's path (TEXT), or the RECORD tuple (int_words, float_words, parameters) as one
    TREE value, lowered by `um_lower_record` as origin/main bindings/usermodel_unpack.mojo:72-80 did."""
    ref p = e.params[at]
    ref value = finals[at]
    if value.kind == SCHEMA_VALUE_TEXT or value.kind == _TREE_VALUE:
        # a saved file, or THE RECORD TUPLE (lane parity-large-a, G04; origin/main bindings/usermodel_unpack.mojo:72-80):
        # the caller's (int_words, float_words, parameters) laid out as one TREE value (core/member_param_tree.mojo's form),
        # each element's numbers flattened in order as the door's `_words_i64` / `_words_f32`; one lowering, one packing
        var objective = e.name == "UserObjective"
        var plan = List[Float32]()
        var wide = ProgramLiterals()
        var kept = List[Float64]()
        try:
            if value.kind == SCHEMA_VALUE_TEXT:
                # (lane w883: a str is a path; the list [form, path] a derived form of the program saved there)
                plan = _lowered(um_record_value(value.text, value.texts), objective, wide, kept)
            else:
                plan = _lowered(bayes_program_record(value, e.name), objective, wide, kept)
        except error:
            _ = schema_hook_refuse(validate, String(error))
            return
        if _too_many_sites(e, plan, validate):
            return
        _plan_put(p.index, plan, wide, objective, words)
        _ = len(plan)  # read through its address above
        words.extend(Span(kept))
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
comptime _NODE_TEXT = SCHEMA_VALUE_TEXT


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
                    mut floats: List[Float32], mut literals: ProgramLiterals, as_int: Bool) raises -> Int:
    """Element `j` of the record (a number, or lists / tuples of numbers at any depth: the door's array admission
    flattens it in C order) as int64 (`as_int`) or float32 words, in `literals` the numbers float32 does not hold;
    returns the node after it. Once per lowering."""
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
            literals.keep(len(floats), Float32(v), v)
            floats.append(Float32(v))
    return end


def bayes_program_record_plan(value: SchemaValue, who: String, mut wide: ProgramLiterals) raises -> List[Float32]:
    """The plan of a program record tuple given as a TREE (the door's `usermodel_plan` tuple branch, :72-80), and in
    `wide` its words that float32 rounded (usermodel/lower.mojo `um_lower_record_wide`)."""
    return bayes_program_record(value, who).lowered(List[Int](), wide)


def _tree_listed(value: SchemaValue, j: Int, count: Int) -> Bool:
    """Whether node j is a tuple or a list of `count` items."""
    var kind = _node_kind(value, j)
    return (kind == _TREE_TUPLE or kind == _TREE_LIST) and _node_count(value, j) == count


def bayes_program_record(value: SchemaValue, who: String) raises -> UmRecord:
    """The record of a program given as a TREE, read out of its nodes once: the tuple (int_words, float_words,
    parameters), or (lane w1098: a program loaded from a file holds the models it solves this way,
    autograd/program_states.mojo) the list of the three, or [form, that list], a derived form of it."""
    var n = len(value.numbers)
    var whole = n > 0 and len(value.exact) == 2 * n
    var derived = whole and _tree_listed(value, 0, 2) and n > 2 and _node_kind(value, 1) == _NODE_TEXT
    var root = 2 if derived else 0
    if not whole or not _tree_listed(value, root, 3):
        raise Error("TypeError: " + who + ": a program record is the tuple (int_words, float_words, parameters)")
    var xi = List[Int64]()
    var xf = List[Float32]()
    var params = List[Float32]()
    var unused_f = List[Float32]()
    var unused_i = List[Int64]()
    var given = ProgramLiterals()  # the numbers of float_words
    var unused = ProgramLiterals()  # (a program's tensors are float32)
    var at = _record_numbers(value, root + 1, who, "int_words", xi, unused_f, unused, True)
    at = _record_numbers(value, at, who, "float_words", unused_i, xf, given, False)
    _ = _record_numbers(value, at, who, "parameters", unused_i, params, unused, False)
    var record = UmRecord(xi^, xf^, params^, given^, who + ": the program record")
    if derived:
        return um_derived_record(record^, value.texts[1])
    return record^


def bayes_param_names_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                           validate: Bool) raises:
    """UserModel `param_names` (stage fit: the door reads it at MCMC.run, bindings/bayes_usermodel_door.mojo:25-52):
    None packs nothing (theta for one input, else theta_0 .. theta_3); ONE str is the door's TypeError (:37-38); lane
    wiring-rows (parity-main G12 W7): a list of str names (a TEXTS value) is packed after the program's plan as
    [count, byte count, the names NUL-ended], which bayes/bayes_member.mojo reads at MCMC.run (the count against the
    program's inputs and repeats, in the door's words :39-51) and answers as the RESULT names of the samples
    (core/member_host_door.mojo `_result_exports`, the method's rename block); a list holding a non-str is the door's
    TypeError (:45-46). A number was refused by its kind text (Python's len()). Once per construction / fit stage."""
    ref value = finals[at]
    _ = e
    if value.kind == SCHEMA_VALUE_NONE:
        return
    if value.kind == SCHEMA_VALUE_TEXT and len(value.texts) == 0:
        _ = schema_hook_refuse(validate, "TypeError: UserModel: param_names must be a sequence of names, one per "
            + "program input")
        return
    if value.kind != SCHEMA_VALUE_TEXT:
        # a list holding a non-str (a nested value, or numbers): the door's item check
        _ = schema_hook_refuse(validate, "TypeError: UserModel: param_names must hold str names")
        return
    var total = 0
    for i in range(len(value.texts)):  # small-loop(the names: one per program input, at most four)
        total += value.texts[i].byte_length() + 1
    var bytes = List[UInt8](capacity=total)
    for i in range(len(value.texts)):  # small-loop(the names' bytes, once per pack)
        var span = value.texts[i].as_bytes()
        for b in range(len(span)):  # small-loop(the bytes of one name)
            bytes.append(span[b])
        bytes.append(UInt8(0))
    while len(words) < BAYES_USER_HEAD:  # small-loop(the head words before the tail, once)
        words.append(0.0)
    words.append(Float64(len(value.texts)))
    words.append(Float64(len(bytes)))
    var start = len(words)
    words.resize(start + member_words_byte_slots(len(bytes)), 0.0)
    if len(bytes) > 0:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()) + 8 * start),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr())),
                      count=len(bytes))
    _ = len(bytes)  # read through its address above


def _site_kernel(name: String) -> Int:
    """A `site_kernels` word's code plus 1 (bayes/samplers.mojo SWEEP_*), 0 for no kernel."""
    if name == "conjugate":
        return 1
    if name == "slice":
        return 2
    if name == "random_walk":
        return 3
    return 0


def bayes_site_kernels_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                            validate: Bool) raises:
    """Gibbs `site_kernels` (module note): None, one str for every block, or a list of str, one a block of the target.
    Whether the count is the target's and a 'conjugate' block has a normal full conditional is the MCMC member's at run,
    which knows the target. Once per construction and fit stage."""
    ref p = e.params[at]
    ref value = finals[at]
    var word = 0
    if value.kind == SCHEMA_VALUE_TEXT:
        var names = List[String]()
        if len(value.texts) == 0:
            names.append(value.text.copy())
        else:
            names = value.texts.copy()
        if len(names) > 4:  # no target has more blocks (bayes/models.mojo MODEL_MAX_SITES)
            _ = schema_hook_refuse(validate, "ValueError: Gibbs: site_kernels names " + String(len(names))
                + " kernels; a target has at most 4 sites")
            return
        var place = 1
        for i in range(len(names)):  # small-loop(the kernels given: at most four)
            var code = _site_kernel(names[i])
            if code == 0:
                _ = schema_hook_refuse(validate, "ValueError: Gibbs: site_kernels must be 'conjugate', 'slice' or "
                    + "'random_walk', got '" + names[i] + "'")
                return
            word += code * place
            place *= 8
        if len(value.texts) == 0:
            word += BAYES_EVERY_SITE
    elif value.kind != SCHEMA_VALUE_NONE:
        _ = schema_hook_refuse(validate, "TypeError: Gibbs: site_kernels must be None, a kernel's name or a list of names, "
            + "one a site")
        return
    schema_word_put(words, p.index, Float64(word))


#: The site names of the samples, by FAMILY block (bayes/bayes_member.mojo BAYES_B_X .. BAYES_B_THETA0 + 3): the
#: door's `_site_name` (bindings/bayes_mcmc_door.mojo:72-87) and a UserModel's default names
#: (bindings/bayes_usermodel_door.mojo:30-36)
comptime BAYES_SITE_COUNT = 12
#: summary's var_names mask bit: names that are no site name follow the mask (a UserModel's param_names, resolved by
#: the state; lane leftovers-b). Bit BAYES_SITE_COUNT alone is an empty var_names
comptime BAYES_SUMMARY_USER_NAMES = 1 << (BAYES_SITE_COUNT + 1)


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
    # lane leftovers-b (wiring-rows doubt G12 W7): a name that is no site name may be a UserModel's param_names name,
    # which only the state knows: such names go after the mask as [count, byte count, the names NUL-ended] with the
    # BAYES_SUMMARY_USER_NAMES bit, and bayes/bayes_member.mojo `_summary` maps each to its site (or refuses it in
    # the same words). Once per call, over the few names given
    var pending = List[UInt8]()
    var pending_count = 0
    if value.kind != SCHEMA_VALUE_NONE:
        var names = _names_of(value)
        for i in range(len(names)):  # small-loop(the names given, once per call)
            var found = -1
            for b in range(BAYES_SITE_COUNT):  # small-loop(the twelve site names)
                if bayes_site_name(b) == names[i]:
                    found = b
            if value.kind != SCHEMA_VALUE_TEXT and value.kind != SCHEMA_VALUE_DICT:
                if schema_hook_refuse(validate, "ValueError: mojolearn.bayes.summary: var_names names " + names[i]
                                      + ", which is not in the data"):
                    return
                continue
            if found < 0:
                var span = names[i].as_bytes()
                for b in range(len(span)):  # small-loop(the bytes of one name)
                    pending.append(span[b])
                pending.append(UInt8(0))
                pending_count += 1
                continue
            mask |= 1 << found
        if mask == 0 and len(names) == 0:
            mask = 1 << BAYES_SITE_COUNT  # an empty list: no site (Python's summary of no keys is {})
    if pending_count > 0:
        mask |= BAYES_SUMMARY_USER_NAMES
        schema_word_put(words, p.index + 1, Float64(pending_count))
        schema_word_put(words, p.index + 2, Float64(len(pending)))
        var start = p.index + 3
        if len(words) < start + member_words_byte_slots(len(pending)):
            words.resize(start + member_words_byte_slots(len(pending)), 0.0)
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()) + 8 * start),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(pending.unsafe_ptr())),
                      count=len(pending))
        _ = len(pending)  # read through its address above
    schema_word_put(words, p.index, Float64(mask))
