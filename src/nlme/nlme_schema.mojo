# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NLME SCHEMA'S PARAMETER HOOK (lane N-NLME, pass 3, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16;
core/schema/nlme.json): every constructor value of `NonlinearMixedEffects` read at once, in the Python door's order
and words, into the NLME member's NEW words (nlme/settings_words.mojo `nlme_settings_words`, the one body; the layout
is its NW_* words).

WHY ONE HOOK FOR ALL 42 VALUES. The Python constructor stores its values and refuses nothing
(bindings/nlme_native_door.mojo `_nlme_initialize`); the door's `_parse` reads and refuses them at EVERY fit, predict
and simulate, in one fixed order that interleaves kinds and values of several parameters (model, parameterization,
method, error, dose_parameters, the three required estimates, theta, eta, eta_model, omega, sigma, covariates, ...).
No stage of the reader reproduces "at every public call, in that order"; so the hook never refuses (construction
refuses nothing, as Python), it PACKS the verdict: the door's readings when every value passes, else the door's
refusal text (status -1), which the member raises at each fit, predict and simulate before anything else of the
call (nlme/nlme_member.mojo), as `_parse` does. The other 41 parameters are read here through `finals` (their kind
texts accept every kind: the door's own words come from this hook).

Attached to `model` (the first value the door reads). Called by core/member_schema_table.mojo `schema_hook` with
`(e, at, finals, mut words, validate)`; `validate` changes nothing (the verdict is packed, never raised). Light:
imports nlme/settings_words.mojo (the reader's types and nlme/layout.mojo only). Once per construction (and once per
fit stage check when `model` was given); a few hundred words; nothing per record.
"""
from core.member_schema_types import SchemaValue, SchemaEstimator
from nlme.settings_words import nlme_settings_words


def nlme_settings_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                       validate: Bool) raises:
    """NonlinearMixedEffects' constructor values (module note) into `words` (the NEW words: replaced whole)."""
    var names = List[String](capacity=len(e.params))
    for i in range(len(e.params)):  # small-loop(the constructor's parameters, once per construction)
        names.append(e.params[i].name.copy())
    var packed = nlme_settings_words(names, finals)
    swap(words, packed)


def nlme_value_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                    validate: Bool) raises:
    """A value `nlme_settings_hook` reads (n_kernel_iter: its list default needs a list reading, and a hook is the
    reading that accepts every kind and leaves the door's words to the one body). Packs nothing."""
    pass
