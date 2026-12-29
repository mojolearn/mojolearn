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

A SETTING OF THE FILE THAT IS NOT SERVED here and is not at its neutral value (num_beams above 1, repetition_penalty other
than 1, ..) is kept by name and refused at the call that it would have changed, before any work and with the calls that do
what it asks (`_own_way`): never dropped, and never at the load.
"""
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_FALSE, JSON_ARRAY, JSON_OBJECT, json_parse, json_member, json_count, json_item, json_kind,
)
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
    if name == "num_return_sequences":
        return "to get several continuations, give the prompt as that many rows with do_sample=True (each row draws its own)"
    if name == "stop_strings" or name == "max_time":
        return "to stop by it, read the ids from CausalLM.stream and close the stream when it is reached"
    if name == "num_beams" or name == "force_words_ids" or name == "constraints":
        return ("to search over beams, give the candidates as the rows of one batch to CausalLM.forward, whose logits score "
                + "them all in one run")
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
    # the settings that are not served, each with the value that changes nothing
    # (the two `encoder_` settings act on a causal model too: its prompt is what they read)
    var ones: List[String] = [
        "num_beams", "repetition_penalty", "encoder_repetition_penalty", "num_return_sequences", "guidance_scale",
    ]
    for k in range(len(ones)):  # small-loop(names)
        if not _neutral(doc, _setting(doc, root, inner, ones[k]), 1.0):
            g.refused.append(ones[k].copy())
    var zeros: List[String] = [
        "min_length", "min_new_tokens", "no_repeat_ngram_size", "encoder_no_repeat_ngram_size", "bad_words_ids",
        "forced_bos_token_id",
        "forced_eos_token_id", "suppress_tokens", "begin_suppress_tokens", "sequence_bias", "force_words_ids",
        "constraints", "exponential_decay_length_penalty", "penalty_alpha", "dola_layers", "stop_strings", "max_time",
        "watermarking_config", "prompt_lookup_num_tokens", "token_healing",
    ]
    for k in range(len(zeros)):  # small-loop(names)
        var at = _setting(doc, root, inner, zeros[k])
        var forced = zeros[k].startswith("forced_") and at >= 0  # an id: 0 is one
        if forced or not _neutral(doc, at, 0.0):
            g.refused.append(zeros[k].copy())
    if not _neutral(doc, _setting(doc, root, inner, "typical_p"), 1.0):
        g.refused_sampling.append(String("typical_p"))
    var cuts: List[String] = ["min_p", "top_h", "epsilon_cutoff", "eta_cutoff"]
    for k in range(len(cuts)):  # small-loop(names)
        if not _neutral(doc, _setting(doc, root, inner, cuts[k]), 0.0):
            g.refused_sampling.append(cuts[k].copy())
    return g^
