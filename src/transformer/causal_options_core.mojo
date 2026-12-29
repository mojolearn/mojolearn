# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GENERATION OPTIONS' CHECKS, ONE BODY (lane lm3c, 2026-12-07): the seven options of generate / stream /
generate_text / stream_text / resume_generation, checked in the door's order and words
(bindings/causal_lm_public_door.mojo `_options`). The door UNPACKS its Python values (their types: bool, int, the
seed's range) and calls `causal_options_admit`; the C library (transformer/causal_lm_core.mojo `causal_stream_options`)
calls it with its finals. Once per stream; nothing per token.
"""
from std.math import isfinite
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from transformer.generation_rules import GenerationRules


struct CausalOptionWords(Copyable, Movable):
    """The admitted options: what a stream keeps."""
    var greedy: Bool
    var seed: UInt64
    var temperature: Float32
    var top_k: Int
    var top_p: Float64
    var eos: List[Int]
    var pad: Int

    def __init__(out self):
        self.greedy = True
        self.seed = UInt64(0)
        self.temperature = Float32(1)
        self.top_k = 0
        self.top_p = 1.0
        self.eos = List[Int]()
        self.pad = 0


def causal_rules_admit(rules: GenerationRules, greedy: Bool, vocab: Int) raises:
    """The ranges of the settings that change a step's scores, in Hugging Face's words. A greedy call reads none of the cuts,
    as it reads no temperature."""
    if not (rules.penalty > 0) or not isfinite(rules.penalty):
        raise Error("ValueError: `penalty` has to be a strictly positive float, but is " + String(rules.penalty))
    if rules.ngram < 0:
        raise Error("ValueError: `ngram_size` has to be a strictly positive integer, but is " + String(rules.ngram))
    if rules.shortest < 0:
        raise Error("ValueError: `min_length` has to be a non-negative integer, but is " + String(rules.shortest))
    for k in range(len(rules.words)):  # small-loop(the bad words)
        if len(rules.words[k]) == 0:
            raise Error("ValueError: `bad_words_ids` has to hold non-empty lists of token ids")
        for j in range(len(rules.words[k])):  # small-loop(one bad word's ids)
            if rules.words[k][j] < 0 or rules.words[k][j] >= vocab:
                raise Error("ValueError: `bad_words_ids`: the token " + String(rules.words[k][j])
                            + " is outside the vocabulary of " + String(vocab))
    if rules.first >= vocab or rules.first < -1:
        raise Error("generation: forced_bos_token_id is outside vocabulary")
    for k in range(len(rules.last)):  # small-loop(the forced last ids)
        if rules.last[k] < 0 or rules.last[k] >= vocab:
            raise Error("generation: forced_eos_token_id is outside vocabulary")
    if greedy:
        return
    if not (rules.typical > 0) or rules.typical > 1:
        raise Error("ValueError: `typical_p` has to be a float > 0 and <= 1, but is " + String(rules.typical))
    if not (rules.epsilon >= 0) or rules.epsilon >= 1:
        raise Error("ValueError: `epsilon_cutoff` has to be a float >= 0 and < 1, but is " + String(rules.epsilon))
    if not (rules.eta >= 0) or rules.eta >= 1:
        raise Error("ValueError: `eta_cutoff` has to be a float >= 0 and < 1, but is " + String(rules.eta))
    if not (rules.min_p >= 0) or rules.min_p > 1:
        raise Error("ValueError: `min_p` has to be a float in the [0, 1] interval, but is " + String(rules.min_p))
    if rules.top_h != 0 and (not (rules.top_h > 0) or rules.top_h > 1):  # (0: none; `generation_top_h`)
        raise Error("ValueError: `top_h` must be in the range (0, 1].")


def causal_options_admit(greedy: Bool, seed_given: Bool, seed: UInt64, temperature: Float64, top_k: Int, top_p: Float64,
                         eos: List[Int], pad_given: Bool, pad: Int, vocab: Int) raises -> CausalOptionWords:
    """The door's `_options` after its type checks: a call without a seed takes the library's fixed one
    (core/seed_none.mojo); temperature / top_k / top_p in range, a top_k above the vocabulary being the vocabulary (Hugging
    Face's TopKLogitsWarper); every EOS id and the pad id inside the vocabulary; the pad defaults to the first EOS id, else
    0."""
    var w = CausalOptionWords()
    w.greedy = greedy
    if seed_given:
        w.seed = seed
    elif not greedy:
        w.seed = seed_of_none(SEED_NONE_SAMPLER, String("generation: no seed"))
    w.temperature = Float32(temperature)
    w.top_k = min(top_k, vocab)
    w.top_p = top_p
    if (w.temperature <= 0 or not isfinite(w.temperature) or w.top_k < 0 or w.top_p <= 0
            or w.top_p > 1 or not isfinite(w.top_p)):
        raise Error("generation: invalid temperature, top_k or top_p")
    for k in range(len(eos)):  # small-loop(the eos token id arguments)
        if eos[k] < 0 or eos[k] >= vocab:
            raise Error("generation: EOS id is outside vocabulary")
        w.eos.append(eos[k])
    w.pad = (w.eos[0] if len(w.eos) else 0) if not pad_given else pad
    if w.pad < 0 or w.pad >= vocab:
        raise Error("generation: pad id is outside vocabulary")
    return w^
