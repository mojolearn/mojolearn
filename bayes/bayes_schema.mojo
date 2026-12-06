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
float_words, parameters) has no C value form: refused in words with the owed work. Any other value: the door's
TypeError (:91-92).

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). Python-free; once per construction (the file is read at each construct-stage reading:
twice per construction). Serial by nature.
"""
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NUMBERS
from core.member_schema_text import schema_word_put, schema_hook_refuse
from core.cluster_member_words import member_words_append_f32
from usermodel.lower import um_lower_file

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


def bayes_program_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                       validate: Bool) raises:
    """UserModel `program` (module note): word `index` the plan's float32 word count, the plan packed after the
    head."""
    ref p = e.params[at]
    ref value = finals[at]
    if value.kind == SCHEMA_VALUE_TEXT:
        var plan = List[Float32]()
        try:
            plan = um_lower_file(value.text)
        except error:
            _ = schema_hook_refuse(validate, String(error))
            return
        schema_word_put(words, p.index, Float64(len(plan)))
        while len(words) < BAYES_USER_HEAD:  # small-loop(the head words before the plan, once)
            words.append(0.0)
        member_words_append_f32(words, Int(plan.unsafe_ptr()), len(plan))
        _ = len(plan)  # read through its address above
        return
    if value.kind == SCHEMA_VALUE_NUMBERS:
        _ = schema_hook_refuse(validate, "NotImplementedError: mojolearn core C API: UserModel: a program record "
            + "tuple (int_words, float_words, parameters) has no C value form yet (owed: three arrays as one value); "
            + "pass the path of a saved program (Program.save)")
        return
    _ = schema_hook_refuse(validate, String(BAYES_PROGRAM_KIND_TEXT))
