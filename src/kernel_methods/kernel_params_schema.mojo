# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NYSTROEM `kernel_params` HOOK (lane w643b, class A of docs/plans/refused_params_2026-12-23.tsv; spec C16), called
by core/member_schema_hooks.mojo `schema_hooks_dispatch` at the parameter's value stage with the hook signature
`(e, at, finals, mut words, validate)` (`validate` False: pack only, never raise).

  nystroem_kernel_params_hook  Nystroem `kernel_params` (core/schema/kernel_approx.json): scikit-learn 1.9.1's
                         `Nystroem._get_kernel_params` (sklearn/kernel_approximation.py:1110-1130): the dict's
                         entries are the kernel's keywords, and each of gamma, degree and coef0 that the estimator's
                         own parameter leaves None is taken from it; an explicit parameter wins over the dict. The
                         kernel is called with `filter_params=True`, so a key the kernel does not take (gamma for
                         'linear', any other name) changes nothing, as here: only gamma, degree and coef0 are read.
                         The values go into the very words the three parameters pack (degree word 2, gamma's kind
                         word 3 = 0 and value word 4, coef0 word 5: core/schema/kernel_approx.json Nystroem), so the
                         fit reads them as it reads the parameters. None or an empty dict packs nothing.

A dict value of the C library is MOJOLEARN_VALUE_DICT (ABI 8): text keys in `keys` with their numbers in `numbers`;
numeric keys leave `keys` empty, which no kernel keyword is. Python-free; once per construction (and set_params). Serial
by nature: a handful of keys.
"""
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_DICT, SCHEMA_VALUE_NONE
from core.member_schema_text import schema_param_index, schema_word_put, schema_hook_refuse

#: Nystroem's pack words (core/schema/kernel_approx.json): degree, gamma's kind (0 a value, 1 None) and value, coef0
comptime _NY_DEGREE_WORD = 2
comptime _NY_GAMMA_KIND_WORD = 3
comptime _NY_GAMMA_WORD = 4
comptime _NY_COEF0_WORD = 5


def _left_none(e: SchemaEstimator, finals: List[SchemaValue], name: String) -> Bool:
    """Whether the estimator's own parameter `name` is None (scikit-learn's `getattr(self, param) is not None`)."""
    var at = schema_param_index(e, name)
    if at < 0 or at >= len(finals):
        return True
    return finals[at].kind == SCHEMA_VALUE_NONE


def nystroem_kernel_params_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                                validate: Bool) raises:
    """Nystroem kernel_params (module note)."""
    ref given = finals[at]  # read in place
    var kernel_at = schema_param_index(e, "kernel")
    if kernel_at >= 0 and kernel_at < len(finals) and finals[kernel_at].text == "precomputed":
        # `Nystroem._get_kernel_params`: a given matrix has no gamma, coef0 or degree, and the dict is not read
        if not (_left_none(e, finals, "gamma") and _left_none(e, finals, "coef0") and _left_none(e, finals, "degree")):
            _ = schema_hook_refuse(validate, "ValueError: Don't pass gamma, coef0 or degree to Nystroem if using a "
                + "callable or precomputed kernel")
        return
    if given.kind != SCHEMA_VALUE_DICT:
        return  # None: the parameters' own words stand
    if len(given.keys) == 0:
        if len(given.numbers) > 0:
            _ = schema_hook_refuse(validate, "TypeError: Nystroem kernel_params keywords must be strings")
        return
    for k in range(len(given.keys)):  # small-loop(the keys of one kernel_params dict)
        if k >= len(given.numbers):
            break
        var x = given.numbers[k]
        if given.keys[k] == "gamma":
            if _left_none(e, finals, "gamma"):
                schema_word_put(words, _NY_GAMMA_KIND_WORD, 0.0)
                schema_word_put(words, _NY_GAMMA_WORD, x)
        elif given.keys[k] == "degree":
            if not (x - x == 0.0) or Float64(Int(x)) != x:
                _ = schema_hook_refuse(validate,
                    "TypeError: mojolearn kernel methods: Nystroem.degree must be a native int")
                return
            if _left_none(e, finals, "degree"):
                schema_word_put(words, _NY_DEGREE_WORD, x)
        elif given.keys[k] == "coef0":
            if _left_none(e, finals, "coef0"):
                schema_word_put(words, _NY_COEF0_WORD, x)
