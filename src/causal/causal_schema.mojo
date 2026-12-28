# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAUSAL SCHEMA'S PARAMETER HOOK (lane causal, E3a META-CAUSAL, 2026-12-07; docs/plans/SCHEMA_READER_SPEC.md C16,
core/schema/causal.json). Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words,
validate)` (`validate` False: pack only, never raise). Python-free; once per construction or call, never per row.

  causal_given_hook   a parameter the door reads at fit for one test only, whose value may be a nested estimator
                      (a hook "with roles" takes every kind, so the C library resolves a handle given to it and nothing
                      is refused before the fit): the nuisance models (propensity_model, model_propensity,
                      model_regression, overall_model, models, cate_models: their classes and fields are read by the
                      C admission, ensemble/meta_admit_causal.mojo), DRLearner's model_final and featurizer (any value
                      but None refused at fit), and the fit keyword inference. Packs, when the parameter
                      has a pack word, the value's form: 0 None, 1 the str 'auto' (econml's spelling of the default),
                      2 anything else (the member refuses it at fit in the door's words, causal/causal_member.mojo),
                      3 the str 'bootstrap' (causal/bootstrap.mojo).
                      Refuses nothing: Python's constructors and fits take these values and the doors refuse them at
                      their own point, which the member keeps.

SECOND BINARY: core/member_schema_table.mojo (generated) imports this file, so every binary that compiles the schema
reader compiles it; it imports nothing but the reader's types and holds no state.
"""
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SCHEMA_PACK_NONE
from core.member_schema_text import schema_word_put

#: The form words `causal_given_hook` packs.
comptime CAUSAL_FORM_NONE = 0
comptime CAUSAL_FORM_AUTO = 1
comptime CAUSAL_FORM_OTHER = 2
comptime CAUSAL_FORM_BOOTSTRAP = 3


def causal_given_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                      validate: Bool) raises:
    """The value's form (module note) into the parameter's pack word; nothing without a pack."""
    ref p = e.params[at]
    if p.pack == SCHEMA_PACK_NONE or at >= len(finals):
        return
    ref value = finals[at]
    var form = CAUSAL_FORM_OTHER
    if value.kind == SCHEMA_VALUE_NONE:
        form = CAUSAL_FORM_NONE
    elif value.kind == SCHEMA_VALUE_TEXT and (
            value.text == "auto" or (value.text == "statsmodels" and e.name == "DRLearner")):
        # (econml's LinearDRLearner: 'auto' IS 'statsmodels', the normal-theory inference of the least-squares final model)
        form = CAUSAL_FORM_AUTO
    elif value.kind == SCHEMA_VALUE_TEXT and value.text == "bootstrap":
        form = CAUSAL_FORM_BOOTSTRAP
    schema_word_put(words, p.index, Float64(form))
