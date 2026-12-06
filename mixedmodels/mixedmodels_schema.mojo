# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MIXED-MODELS SCHEMA'S KINDS AND PARAMETER HOOKS (lane N-MIXBAYES, pass 3, 2026-12-06; C_LIBRARY_PASS3_SPEC.md
5.1 MIXEDMODELS, family 48; docs/plans/SCHEMA_READER_SPEC.md C16).

THE KINDS of family 48 (core/schema/mixedmodels.json): 0 GEE, 1 MixedLM, 2 MixedGLM (fitted models: their Results
objects are the state's attributes), and the SPECIFICATIONS (role "spec": made by name, never fitted, passed as
`family` / `cov_struct`): 3 Gaussian, 4 Binomial, 5 Poisson (the `families`), 6 Independence, 7 Exchangeable,
8 Autoregressive (the `cov_struct` structures). Python's namespaces `families` and `cov_struct` hold these classes
and nothing else: a C caller names the class itself.

A SPECIFICATION'S WORDS (its NEW words, which a model's hook reads through the nested value's `words`, M-GP's
SHARED NEED R1-1 / R1-2: `SchemaNested.words`):
  Gaussian / Binomial / Poisson   [kind, link given (0 / 1), the link word's byte count, then its bytes packed
                                  eight per word (core/cluster_member_words.mojo `member_words_append_text`)]
                                  (`mm_link_hook`: the link's "class word" as the door's `_class_word` reads it,
                                  bindings/mixedmodels_unpack.mojo:106-111: a str lower-cased, any other value the
                                  lower-cased name of its type)
  Independence / Exchangeable     [kind]
  Autoregressive                  [kind, grid: 0 None, 1 truthy, 2 falsy] (`mm_grid_hook`)

THE HOOKS of the models (stage fit, as the Python door reads them at fit):
  `mm_family_hook`  family: None (Gaussian), a str ('gaussian' / 'binomial' / 'poisson', any case), or a family
                    specification's handle (a value of any other kind, or another class's handle, is read as its
                    type's name and refused), then the canonical link; MixedGLM refuses Gaussian. The door's
                    `mm_family_code` (bindings/mixedmodels_unpack.mojo:114-141) and its MixedGLM check
                    (bindings/mixedmodels_lmm_door.mojo:235-237), word for word. Packs the MM_FAMILY_* code.
  `mm_cov_hook`     cov_struct: None (independence), a str ('independence' / 'exchangeable' / 'autoregressive' /
                    'ar1'), or a structure specification's handle; Autoregressive(grid=False) refused. The door's
                    `mm_cov_code` (:144-165). Packs the MM_COV_* code.
A hook given an estimator value needs the reader to hand it one (SHARED NEED R1-B of the lane's RESULT: a hook
parameter with "roles" takes ESTIMATOR values) and the specification's words (M-GP's R1-1 / R1-2).

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). Python-free; once per construction and per fit stage. Serial by nature (a handful of words).
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR,
)
from core.member_schema_text import schema_word_put, schema_hook_refuse, schema_text_type
from core.member_families import MEMBER_FAMILY_MIXEDMODELS
from core.cluster_member_words import member_words_append_text, member_words_take_text, member_words_byte_slots
from mixedmodels.common import MM_FAMILY_GAUSSIAN, MM_FAMILY_BINOMIAL, MM_FAMILY_POISSON

#: The kinds of family 48 (module note).
comptime MM_KIND_GEE = 0
comptime MM_KIND_MIXEDLM = 1
comptime MM_KIND_MIXEDGLM = 2
comptime MM_SPEC_GAUSSIAN = 3
comptime MM_SPEC_BINOMIAL = 4
comptime MM_SPEC_POISSON = 5
comptime MM_SPEC_INDEPENDENCE = 6
comptime MM_SPEC_EXCHANGEABLE = 7
comptime MM_SPEC_AUTOREGRESSIVE = 8
comptime MM_KIND_COUNT = 9
#: mixedmodels/gee.mojo MM_COV_INDEPENDENCE / _EXCHANGEABLE / _AR1 (restated here so the schema hooks import no fit
#: body; mixedmodels_member.mojo checks the two agree at compile time)
comptime MM_SCHEMA_COV_INDEPENDENCE = 0
comptime MM_SCHEMA_COV_EXCHANGEABLE = 1
comptime MM_SCHEMA_COV_AR1 = 2
#: a family specification's words: [kind, link given, link byte count, bytes...]
comptime MM_SPEC_LINK_GIVEN = 1
comptime MM_SPEC_LINK_BYTES = 2
comptime MM_SPEC_LINK_HEAD = 3
#: Autoregressive's grid word
comptime MM_SPEC_GRID = 1
comptime MM_GRID_NONE = 0
comptime MM_GRID_TRUE = 1
comptime MM_GRID_FALSE = 2


def mm_is_spec(kind: Int) -> Bool:
    """A specification kind of family 48 (3-8)."""
    return kind >= MM_SPEC_GAUSSIAN and kind <= MM_SPEC_AUTOREGRESSIVE


def _class_word(value: SchemaValue) -> String:
    """The door's `_class_word` (bindings/mixedmodels_unpack.mojo:106-111): a str lower-cased, any other value the
    lower-cased name of its type (an estimator handle: its class)."""
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.lower()
    return schema_text_type(value).lower()


def _truthy(value: SchemaValue) -> Bool:
    """Python's bool() of a value (None False)."""
    if value.kind == SCHEMA_VALUE_NONE:
        return False
    if value.kind == SCHEMA_VALUE_INT or value.kind == SCHEMA_VALUE_FLOAT or value.kind == SCHEMA_VALUE_BOOL:
        return value.number != 0.0
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.byte_length() > 0
    if value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY:
        return len(value.numbers) > 0
    if value.kind == SCHEMA_VALUE_DICT:
        return len(value.keys) > 0 or len(value.numbers) > 0
    return True


def mm_link_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                 validate: Bool) raises:
    """A family specification's `link` (module note): word `index` 1 when given, `index + 1` the byte count of its
    class word, the bytes appended. Never refuses: the model that reads the specification judges the link at its
    fit, in its own name (the door's words)."""
    ref p = e.params[at]
    ref value = finals[at]
    if value.kind == SCHEMA_VALUE_NONE:
        schema_word_put(words, p.index, 0.0)
        schema_word_put(words, p.index + 1, 0.0)
        return
    var word = _class_word(value)
    schema_word_put(words, p.index, 1.0)
    schema_word_put(words, p.index + 1, Float64(word.byte_length()))
    while len(words) < MM_SPEC_LINK_HEAD:  # small-loop(the head words before the link's bytes, once)
        words.append(0.0)
    member_words_append_text(words, word)  # eight bytes per word (core/cluster_member_words.mojo)
    _ = validate


def mm_grid_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                 validate: Bool) raises:
    """Autoregressive's `grid` (module note): 0 None, 1 truthy, 2 falsy. Never refuses: the model refuses grid=False
    at its fit, in its own name (bindings/mixedmodels_unpack.mojo:157-162)."""
    ref p = e.params[at]
    ref value = finals[at]
    var code = MM_GRID_NONE
    if value.kind != SCHEMA_VALUE_NONE:
        code = MM_GRID_TRUE if _truthy(value) else MM_GRID_FALSE
    schema_word_put(words, p.index, Float64(code))
    _ = validate


def _spec_link(spec: List[Float64]) raises -> String:
    """The link word a family specification's words carry ("" none)."""
    if len(spec) < MM_SPEC_LINK_HEAD or spec[MM_SPEC_LINK_GIVEN] == 0.0:
        return String("")
    var count = Int(spec[MM_SPEC_LINK_BYTES])
    if len(spec) < MM_SPEC_LINK_HEAD + member_words_byte_slots(count):
        return String("")
    var text = member_words_take_text(Int(spec.unsafe_ptr()), MM_SPEC_LINK_HEAD, count)
    _ = len(spec)  # read through its address above
    return text^


def mm_family_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                   validate: Bool) raises:
    """GEE / MixedGLM `family` (module note): the door's `mm_family_code`, then MixedGLM's Gaussian refusal."""
    ref p = e.params[at]
    ref value = finals[at]
    var who = e.name
    var code = MM_FAMILY_GAUSSIAN
    if value.kind != SCHEMA_VALUE_NONE:
        var word = _class_word(value)
        var canonical = String("")
        if word == "gaussian":
            code = MM_FAMILY_GAUSSIAN
            canonical = String("identity")
        elif word == "binomial":
            code = MM_FAMILY_BINOMIAL
            canonical = String("logit")
        elif word == "poisson":
            code = MM_FAMILY_POISSON
            canonical = String("log")
        else:
            if schema_hook_refuse(validate, "ValueError: " + who + ": family must be Gaussian, Binomial or Poisson (got "
                                  + word + ")"):
                return
        if value.kind == SCHEMA_VALUE_ESTIMATOR and len(value.nested) > 0:
            # an object's `link` attribute, when present and not None, must name the canonical link (the door reads
            # it only for a non-str value); a specification of this family carries it in its words
            ref nested = value.nested[0]
            if nested.family == MEMBER_FAMILY_MIXEDMODELS and nested.kind >= MM_SPEC_GAUSSIAN and (
                    nested.kind <= MM_SPEC_POISSON):
                var link = _spec_link(nested.words)
                if link.byte_length() > 0 and link != canonical:
                    if schema_hook_refuse(validate, "ValueError: " + who + ": only the canonical link is available ("
                                          + canonical + " for " + word + "; got " + link + ")"):
                        return
    if e.kind == MM_KIND_MIXEDGLM and code == MM_FAMILY_GAUSSIAN:
        if schema_hook_refuse(validate, "ValueError: MixedGLM: family must be Binomial or Poisson (use MixedLM for a "
                              + "Gaussian response)"):
            return
    schema_word_put(words, p.index, Float64(code))


def mm_cov_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                validate: Bool) raises:
    """GEE `cov_struct` (module note): the door's `mm_cov_code`."""
    ref p = e.params[at]
    ref value = finals[at]
    var who = e.name
    var code = MM_SCHEMA_COV_INDEPENDENCE
    if value.kind != SCHEMA_VALUE_NONE:
        var word = _class_word(value)
        if word == "independence":
            code = MM_SCHEMA_COV_INDEPENDENCE
        elif word == "exchangeable":
            code = MM_SCHEMA_COV_EXCHANGEABLE
        elif word == "autoregressive" or word == "ar1":
            code = MM_SCHEMA_COV_AR1
            if value.kind == SCHEMA_VALUE_ESTIMATOR and len(value.nested) > 0:
                ref nested = value.nested[0]
                if (nested.family == MEMBER_FAMILY_MIXEDMODELS and nested.kind == MM_SPEC_AUTOREGRESSIVE
                        and len(nested.words) > MM_SPEC_GRID and Int(nested.words[MM_SPEC_GRID]) == MM_GRID_FALSE):
                    if schema_hook_refuse(validate, "ValueError: " + who + ": Autoregressive(grid=False) is not "
                                          + "available; the moment estimator of the autoregressive parameter is used: "
                                          + "pass Autoregressive(grid=True)"):
                        return
        else:
            if schema_hook_refuse(validate, "ValueError: " + who + ": cov_struct must be Independence, Exchangeable or "
                                  + "Autoregressive (got " + word + ")"):
                return
    schema_word_put(words, p.index, Float64(code))
