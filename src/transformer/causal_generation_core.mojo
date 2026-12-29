# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A LOADED MODEL'S OWN GENERATION DEFAULTS (lane w1054, 2026-12-28): what CausalLM.load reads of the checkpoint
directory's generation_config.json, or of config.json without one, and what generate / stream / generate_text /
stream_text take of it for the words a call does not give, as Hugging Face's GenerationConfig and generate (behaviour
only). The files are read once, at the load; nothing is fetched.

THE ORDER: the call's word, then the model's file, then Hugging Face's global default (do_sample False, temperature 1,
top_k 50, top_p 1, no end id, 20 new tokens). In config.json a value the document's top level lacks is its text_config's.

THE LENGTH: max_new_tokens of the call or the file; else the file's max_length, which counts the prompt; else 20 new
tokens, no further than the model's max_position_embeddings.

THE RULES AND THE SEARCH (transformer/generation_rules.mojo, transformer/generation_beams.mojo) are in the same order: the
repetition penalty, the n-gram size, the shortest length (min_new_tokens before min_length), the bad words, the forced
ids, the typical, epsilon and eta cuts; the beams, their length penalty, when they stop, the sequences returned.

A SETTING OF THE FILE THAT IS NOT SERVED here and is not at its neutral value (guidance_scale other than 1, ..) is kept by name and refused at the call that it would have changed, before any work and with the calls that do
what it asks (`_own_way`): never dropped, and never at the load.
"""
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_FALSE, JSON_ARRAY, JSON_OBJECT, JSON_STRING, json_parse, json_member, json_count, json_item,
    json_kind, json_string,
)
from transformer.generation_beams import BEAM_EARLY_NEVER, BEAM_EARLY_NO, BEAM_EARLY_YES
from transformer.generation_rules import GenerationRules
from transformer.hf_config_plan import hf_json_value, CONFIG_INT, CONFIG_FLOAT, CONFIG_BOOL

#: Hugging Face's `max_length` of a call and a model that state no length, taken as new tokens
comptime GENERATION_NEW_TOKENS = 20


struct CausalGeneration(Copyable, Movable):
    """The defaults of one model. `source`: the file's name and a line's end before its text, "" for a model of no file;
    what a saved model carries (`causal_generation_of` reads it again)."""
    var source: String
    var file: String
    var do_sample: Bool
    var temperature: Float64
    var top_k: Int
    var top_p: Float64
    var eos: List[Int]
    var pad_given: Bool
    var pad: Int
    var max_new: Int  # -1: not stated
    var max_length: Int  # -1: not stated
    var rules: GenerationRules  # `shortest` is min_length
    var min_new: Int  # -1: not stated
    var beams: Int
    var length_penalty: Float64
    var early: Int  # BEAM_EARLY_*
    var returned: Int
    var refused: List[String]  # the settings not served, of every call and of a sampling one
    var refused_sampling: List[String]

    def __init__(out self):
        self.source = String()
        self.file = String()
        self.do_sample = False
        self.temperature = 1.0
        self.top_k = 50
        self.top_p = 1.0
        self.eos = List[Int]()
        self.pad_given = False
        self.pad = 0
        self.max_new = -1
        self.max_length = -1
        self.rules = GenerationRules()
        self.min_new = -1
        self.beams = 1
        self.length_penalty = 1.0
        self.early = BEAM_EARLY_NO
        self.returned = 1
        self.refused = List[String]()
        self.refused_sampling = List[String]()

    def admit(self, greedy: Bool) raises:
        """The refusal of a setting that this call would have used."""
        var told = "NotImplementedError: generation: the model's " + self.file + " sets "
        if len(self.refused) > 0:
            raise Error(told + self.refused[0]
                + ", which is not served; take it out of the file, or set it to null, to generate without it; "
                + _own_way(self.refused[0]))
        if not greedy and len(self.refused_sampling) > 0:
            raise Error(told + self.refused_sampling[0]
                + ", which is not served; pass do_sample=False, or take it out of the file, to generate without it; "
                + _own_way(self.refused_sampling[0]))

    def new_tokens(self, prompt: Int, ceiling: Int) raises -> Int:
        """The new tokens of a call that states none, after a prompt of `prompt` ids; `ceiling`: the model's
        max_position_embeddings, 0 for none."""
        if self.max_new >= 0:
            return self.max_new
        var whole = self.max_length
        if whole < 0:
            whole = prompt + GENERATION_NEW_TOKENS
            if ceiling > 0:
                whole = min(whole, ceiling)
        if prompt >= whole:
            raise Error("ValueError: Input length of input_ids is " + String(prompt) + ", but `max_length` is set to "
                + String(whole) + ". This can lead to unexpected behavior. You should consider increasing `max_length` "
                + "or, better yet, setting `max_new_tokens`.")
        return whole - prompt


def _own_way(name: String) -> String:
    """How this library's calls give what the setting `name` asks for. Error path only."""
    if name == "stop_strings" or name == "max_time":
        return "to stop by it, read the ids from CausalLM.stream and close the stream when it is reached"
    if name == "force_words_ids" or name == "constraints":
        return ("to say which tokens may follow, use bad_words_ids, forced_bos_token_id and forced_eos_token_id, which hold for "
                + "every beam of num_beams")
    return ("to apply it, run CausalLM.forward(ids, state) and CausalLM.step(ids, state), which answer each step's logits, and "
            + "pick from the logits it changes")


def _setting(doc: JsonDoc, root: Int, inner: Int, name: String) -> Int:
    """The node of a setting; -1 for one that is absent or null."""
    var node = json_member(doc, root, name)
    if json_kind(doc, node) == JSON_NULL:
        node = json_member(doc, inner, name)
    return -1 if json_kind(doc, node) == JSON_NULL else node


def _number(doc: JsonDoc, node: Int, file: String, name: String) raises -> Float64:
    var v = hf_json_value(doc, node)
    if v.tag != CONFIG_INT and v.tag != CONFIG_FLOAT:
        raise Error("TypeError: " + file + ": " + name + " must be a number")
    return v.f


def _integer(doc: JsonDoc, node: Int, file: String, name: String) raises -> Int:
    var v = hf_json_value(doc, node)
    if v.tag != CONFIG_INT:
        raise Error("TypeError: " + file + ": " + name + " must be an integer")
    return v.i


def _neutral(doc: JsonDoc, node: Int, value: Float64) -> Bool:
    """Whether a setting changes nothing: its neutral number, false, or an empty list or object."""
    var kind = json_kind(doc, node)
    if kind == JSON_NULL or kind == JSON_FALSE:
        return True
    if kind == JSON_ARRAY or kind == JSON_OBJECT:
        return json_count(doc, node) == 0
    var v = hf_json_value(doc, node)
    return (v.tag == CONFIG_INT or v.tag == CONFIG_FLOAT) and v.f == value


def generation_word_lists(text: String) raises -> List[List[Int]]:
    """`bad_words_ids` from its JSON text: a list of lists of token ids."""
    var raw = List[UInt8](capacity=text.byte_length())
    raw.extend(text.as_bytes())
    var doc = JsonDoc()
    var root = json_parse(doc, raw)
    return _word_lists(doc, root, String("generation"))


def _word_lists(doc: JsonDoc, node: Int, file: String) raises -> List[List[Int]]:
    if json_kind(doc, node) != JSON_ARRAY or json_count(doc, node) == 0:
        raise Error("ValueError: " + file + ": `bad_words_ids` has to be a non-empty list of lists of token ids")
    var out = List[List[Int]]()
    for k in range(json_count(doc, node)):  # small-loop(the bad words)
        var word = json_item(doc, node, k)
        if json_kind(doc, word) != JSON_ARRAY or json_count(doc, word) == 0:
            raise Error("ValueError: " + file + ": `bad_words_ids` has to be a list of non-empty lists of token ids")
        var ids = List[Int]()
        for j in range(json_count(doc, word)):  # small-loop(one bad word's ids)
            ids.append(_integer(doc, json_item(doc, word, j), file, "bad_words_ids"))
        out.append(ids^)
    return out^


def _rules_of_file(doc: JsonDoc, root: Int, inner: Int, mut g: CausalGeneration) raises:
    """The rules and the search of the file (module note). A value outside its range is refused at the call that reads it."""
    var node = _setting(doc, root, inner, "repetition_penalty")
    if node >= 0:
        g.rules.penalty = _number(doc, node, g.file, "repetition_penalty")
    node = _setting(doc, root, inner, "no_repeat_ngram_size")
    if node >= 0:
        g.rules.ngram = _integer(doc, node, g.file, "no_repeat_ngram_size")
    node = _setting(doc, root, inner, "min_length")
    if node >= 0:
        g.rules.shortest = _integer(doc, node, g.file, "min_length")
    node = _setting(doc, root, inner, "min_new_tokens")
    if node >= 0:
        g.min_new = _integer(doc, node, g.file, "min_new_tokens")
    node = _setting(doc, root, inner, "bad_words_ids")
    if json_count(doc, node) > 0:
        g.rules.words = _word_lists(doc, node, g.file)
    node = _setting(doc, root, inner, "forced_bos_token_id")
    if node >= 0:
        g.rules.first = _integer(doc, node, g.file, "forced_bos_token_id")
    node = _setting(doc, root, inner, "forced_eos_token_id")
    if json_kind(doc, node) == JSON_ARRAY:
        for k in range(json_count(doc, node)):  # small-loop(the forced last ids)
            g.rules.last.append(_integer(doc, json_item(doc, node, k), g.file, "forced_eos_token_id"))
    elif node >= 0:
        g.rules.last.append(_integer(doc, node, g.file, "forced_eos_token_id"))
    node = _setting(doc, root, inner, "typical_p")
    if node >= 0:
        g.rules.typical = _number(doc, node, g.file, "typical_p")
    node = _setting(doc, root, inner, "epsilon_cutoff")
    if node >= 0:
        g.rules.epsilon = _number(doc, node, g.file, "epsilon_cutoff")
    node = _setting(doc, root, inner, "eta_cutoff")
    if node >= 0:
        g.rules.eta = _number(doc, node, g.file, "eta_cutoff")
    node = _setting(doc, root, inner, "num_beams")
    if node >= 0:
        g.beams = _integer(doc, node, g.file, "num_beams")
    node = _setting(doc, root, inner, "length_penalty")
    if node >= 0:
        g.length_penalty = _number(doc, node, g.file, "length_penalty")
    node = _setting(doc, root, inner, "num_return_sequences")
    if node >= 0:
        g.returned = _integer(doc, node, g.file, "num_return_sequences")
    node = _setting(doc, root, inner, "early_stopping")
    if json_kind(doc, node) == JSON_STRING and json_string(doc, node) == "never":
        g.early = BEAM_EARLY_NEVER
    elif node >= 0:
        var v = hf_json_value(doc, node)
        if v.tag != CONFIG_BOOL:
            raise Error("ValueError: " + g.file + ": `early_stopping` must be a boolean or 'never'")
        g.early = BEAM_EARLY_YES if v.truthy else BEAM_EARLY_NO


def causal_generation_of(source: String) raises -> CausalGeneration:
    """The defaults of `source` (CausalGeneration.source)."""
    var g = CausalGeneration()
    if source == "":
        return g^
    var cut = source.find("\n")
    g.source = source.copy()
    g.file = String(source[byte=0:cut])
    var text = String(source[byte=cut + 1:])
    var raw = List[UInt8](capacity=text.byte_length())
    raw.extend(text.as_bytes())
    var doc = JsonDoc()
    var root = json_parse(doc, raw)
    if json_kind(doc, root) != JSON_OBJECT:
        raise Error("ValueError: " + g.file + " is not a JSON object")
    var inner = json_member(doc, root, "text_config") if g.file == "config.json" else -1
    var node = _setting(doc, root, inner, "do_sample")
    if node >= 0:
        var v = hf_json_value(doc, node)
        if v.tag != CONFIG_BOOL:
            raise Error("TypeError: " + g.file + ": do_sample must be true or false")
        g.do_sample = v.truthy
    node = _setting(doc, root, inner, "temperature")
    if node >= 0:
        g.temperature = _number(doc, node, g.file, "temperature")
    node = _setting(doc, root, inner, "top_k")
    if node >= 0:
        g.top_k = _integer(doc, node, g.file, "top_k")
    node = _setting(doc, root, inner, "top_p")
    if node >= 0:
        g.top_p = _number(doc, node, g.file, "top_p")
    node = _setting(doc, root, inner, "max_new_tokens")
    if node >= 0:
        g.max_new = _integer(doc, node, g.file, "max_new_tokens")
    node = _setting(doc, root, inner, "max_length")
    if node >= 0:
        g.max_length = _integer(doc, node, g.file, "max_length")
    node = _setting(doc, root, inner, "pad_token_id")
    if node >= 0:
        g.pad_given = True
        g.pad = _integer(doc, node, g.file, "pad_token_id")
    node = _setting(doc, root, inner, "eos_token_id")
    if json_kind(doc, node) == JSON_ARRAY:
        for k in range(json_count(doc, node)):  # small-loop(the end ids of one model)
            g.eos.append(_integer(doc, json_item(doc, node, k), g.file, "eos_token_id"))
    elif node >= 0:
        g.eos.append(_integer(doc, node, g.file, "eos_token_id"))
    _rules_of_file(doc, root, inner, g)
    # the settings that are not served, each with the value that changes nothing
    # (the two `encoder_` settings act on a causal model too: its prompt is what they read)
    var ones: List[String] = ["encoder_repetition_penalty", "guidance_scale"]
    for k in range(len(ones)):  # small-loop(names)
        if not _neutral(doc, _setting(doc, root, inner, ones[k]), 1.0):
            g.refused.append(ones[k].copy())
    var zeros: List[String] = [
        "encoder_no_repeat_ngram_size", "suppress_tokens", "begin_suppress_tokens", "sequence_bias", "force_words_ids",
        "constraints", "exponential_decay_length_penalty", "penalty_alpha", "dola_layers", "stop_strings", "max_time",
        "watermarking_config", "prompt_lookup_num_tokens", "token_healing",
    ]
    for k in range(len(zeros)):  # small-loop(names)
        if not _neutral(doc, _setting(doc, root, inner, zeros[k]), 0.0):
            g.refused.append(zeros[k].copy())
    var cuts: List[String] = ["min_p", "top_h"]
    for k in range(len(cuts)):  # small-loop(names)
        if not _neutral(doc, _setting(doc, root, inner, cuts[k]), 0.0):
            g.refused_sampling.append(cuts[k].copy())
    return g^
