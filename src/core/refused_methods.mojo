# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""METHODS OF THE REFERENCE THAT ARE REFUSED IN WORDS (lane w1107, 2026-12-29): PyTorch has them, this library has not, and
the refusal says why and what to call instead. The words are the "why" of the file's "refused_methods" in
core/schema/<file>.json (tools/ops/gen_member_schema.py `check_refused_methods` holds the two equal), which Python's
classes read; every other caller reads them here:

  the optimizers' hooks and `profile_hook_step`     a function of the caller never runs inside an operation (AGENTS.md)
  `get_lr` of ReduceLROnPlateau, SequentialLR and ChainedScheduler     PyTorch's raises NotImplementedError
  `reset_parameters` of the convolutions a model draws     the layer holds no weights

A leaf: imported by capi/removed_names.mojo (the C library's root) and core/verify_run.mojo, by no unit of the product.
Read on the refusal path only, after the lookup by name found nothing."""

comptime _HOOKS_WHY = "no function of the caller runs inside an operation of this library; call it yourself before or after step(), state_dict() or load_state_dict()"
comptime _GET_LR_WHY = "it has no rule of its own there, and PyTorch raises NotImplementedError; get_last_lr() answers the rates in use"
comptime _RESET_WHY = "this layer holds no weights: the model it is given to draws them; make the model again for new ones"


def _hook(name: String) -> Bool:
    return (name == "register_step_pre_hook" or name == "register_step_post_hook"
            or name == "register_state_dict_pre_hook" or name == "register_state_dict_post_hook"
            or name == "register_load_state_dict_pre_hook" or name == "register_load_state_dict_post_hook"
            or name == "profile_hook_step")


def _optimizer(owner: String) -> Bool:
    return (owner == "SGD" or owner == "Adam" or owner == "AdamW" or owner == "RMSprop" or owner == "Adagrad"
            or owner == "Lion" or owner == "Adafactor" or owner == "LAMB" or owner == "Adamax" or owner == "NAdam"
            or owner == "RAdam" or owner == "Adadelta")


def refused_method_words(owner: String, name: String) -> String:
    """Why class `owner` has no method `name` of the reference; "" for any other name. A few string compares."""
    if _hook(name):
        return String(_HOOKS_WHY) if _optimizer(owner) else String("")
    if name == "get_lr" and (owner == "ReduceLROnPlateau" or owner == "SequentialLR" or owner == "ChainedScheduler"):
        return String(_GET_LR_WHY)
    if name == "reset_parameters" and (owner == "Conv3d" or owner == "ConvTranspose2d" or owner == "ConvTranspose3d"):
        return String(_RESET_WHY)
    return String("")


def refused_method_error(owner: String, name: String) -> String:
    """The refusal of a call of method `name` that class `owner` has not: Python's words, with the reason when it is one
    of the reference's (`refused_method_words`)."""
    var text = "AttributeError: '" + owner + "' object has no attribute '" + name + "'"
    var why = refused_method_words(owner, name)
    return text + ": " + why if why.byte_length() > 0 else text
