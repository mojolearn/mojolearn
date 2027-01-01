# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A NESTED ESTIMATOR'S OWN CONSTRUCTION WORDS AS PLAIN WORDS (lane nested-meta, P3 a4; 2026-12-09): for an owner that
keeps a nested estimator as NEW words and rebuilds its plan from them (the IterativeImputer owner,
x_prep/meta_iterimp_owner.mojo `_new`), the words its META's member set reads from the plan itself: its fit option
words and fit flags (`MemberPlan.fit_options` / `fit_flags`), its call-stage option words (`call_options`) and its lent
array words (`lent_*`, the float32 words beside them). ONE layout, written by the admission
(model_selection/meta_admit_select.mojo `_iterimp_own`) and read by the owner's NEW:

    [nf, nf fit words, fit flags (int64 bits), nc, nc call words, na, rows, cols, slot, na float32 values as float64,
     cw_form, cw_word, ns, ns class_weight spec words (nested-meta AUDIT H)]

A float32 widened to float64 and narrowed back is the same float32, so the lent words come back bit for bit. No
Python, no state; once per construction (serial by nature: a handful of words).
"""
from std.memory import bitcast
from core.abi.abi_core import MemberPlan


def member_plan_own_words(plan: MemberPlan, aux: List[Float32], mut words: List[Float64]):
    """`plan`'s own construction words and its lent words `aux`, appended to `words` (module note)."""
    words.append(Float64(len(plan.fit_options)))
    for k in range(len(plan.fit_options)):  # small-loop(the fit option words)
        words.append(plan.fit_options[k])
    words.append(bitcast[DType.float64](Int64(plan.fit_flags)))
    words.append(Float64(len(plan.call_options)))
    for k in range(len(plan.call_options)):  # small-loop(the call option words)
        words.append(plan.call_options[k])
    words.append(Float64(len(aux)))
    words.append(Float64(plan.lent_rows))
    words.append(Float64(plan.lent_cols))
    words.append(Float64(plan.lent_slot))
    for k in range(len(aux)):  # small-loop(the lent array words, once per construction)
        words.append(Float64(aux[k]))
    # nested-meta AUDIT H: its class_weight DICT (cw_form, cw_word, the spec's length and words), read over each
    # classifier step's values (core/member_plan_cw.mojo `member_plan_cw_values`); [0, -1, 0] without one
    words.append(Float64(plan.cw_form))
    words.append(Float64(plan.cw_word))
    words.append(Float64(len(plan.cw_keys)))
    for k in range(len(plan.cw_keys)):  # small-loop(the dict's spec words, once per construction)
        words.append(plan.cw_keys[k])


def member_plan_own_read(words: List[Float64], at: Int, mut plan: MemberPlan, mut aux: List[Float32]) raises -> Int:
    """The words `member_plan_own_words` wrote from `at` back onto `plan` (its fit and call words, flags and lent
    shape) and into `aux` (the lent words; the caller points `plan.lent` at them where they will live). Answers the
    index after them. Raises the member ABI's words for a short list."""
    var i = at
    if i >= len(words):
        return i  # an owner made with none (every word list written before this lane)
    var nf = Int(words[i])
    if nf < 0 or i + 1 + nf + 2 > len(words):
        raise Error("mojolearn: internal error (please report it): a nested estimator's own words are malformed (fit words)")
    i += 1
    plan.fit_options = List[Float64](capacity=nf)
    for k in range(nf):  # small-loop(the fit option words)
        plan.fit_options.append(words[i + k])
    i += nf
    plan.fit_flags = Int(bitcast[DType.int64](words[i]))
    i += 1
    var nc = Int(words[i])
    if nc < 0 or i + 1 + nc + 4 > len(words):
        raise Error("mojolearn: internal error (please report it): a nested estimator's own words are malformed (call words)")
    i += 1
    plan.call_options = List[Float64](capacity=nc)
    for k in range(nc):  # small-loop(the call option words)
        plan.call_options.append(words[i + k])
    i += nc
    var na = Int(words[i])
    if na < 0 or i + 4 + na > len(words):
        raise Error("mojolearn: internal error (please report it): a nested estimator's own words are malformed (lent words)")
    plan.lent_rows = Int(words[i + 1])
    plan.lent_cols = Int(words[i + 2])
    plan.lent_slot = Int(words[i + 3])
    i += 4
    aux = List[Float32](capacity=na)
    for k in range(na):  # small-loop(the lent array words, once per construction)
        aux.append(Float32(words[i + k]))
    i += na
    if i >= len(words):
        return i  # an owner written before nested-meta AUDIT H: no class_weight block
    if i + 3 > len(words):
        raise Error("mojolearn: internal error (please report it): a nested estimator's own words are malformed (class_weight)")
    plan.cw_form = Int(words[i])
    plan.cw_word = Int(words[i + 1])
    var ns = Int(words[i + 2])
    if ns < 0 or i + 3 + ns > len(words):
        raise Error("mojolearn: internal error (please report it): a nested estimator's own words are malformed (class_weight)")
    i += 3
    plan.cw_keys = List[Float64](capacity=ns)
    for k in range(ns):  # small-loop(the dict's spec words, once per construction)
        plan.cw_keys.append(words[i + k])
    return i + ns
