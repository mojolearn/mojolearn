# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SCVI'S SETTINGS AS CORE WORDS (lane nn-scvi, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.2, 8 family 69): the
NEW word layout of the SCVI member (autograd/scvi_member.mojo), the schema hook of the named constructor `SCVI.load`
(core/schema/nn_scvi.json) and the door's per-setting checks (bindings/scvi_pyapi_door.mojo `_int`, `_opt_int`,
`_float`, `_choice` :57-91, `_config_words` :172-199, the fit words :580-597) over core values, for the two paths whose
settings do not come through the schema reader: a model file's `init_<name>` members (SCVI.load, the bytes form of
mojolearn_model_load) and nothing else. Kept apart from the member so the schema table (which imports the hook) links
no model, executor or kernel. Python-free.

THE NEW WORDS (core/schema/nn_scvi.json packs them, `SCVI_W_*` below; the door's word for each setting):
  [0] the kind (0); [1] n_hidden; [2] n_latent; [3] n_layers; [4] dropout_rate; [5] dispersion ('gene' 0,
  'gene-batch' 1, 'gene-label' 2, 'gene-cell' 3); [6] gene_likelihood ('zinb' 0, 'nb' 1, 'poisson' 2);
  [7] latent_distribution ('normal' 0, 'ln' 1); [8] use_observed_lib_size; [9] encode_covariates;
  [10] deeply_inject_covariates; [11] use_batch_norm ('none' 0, 'encoder' 1, 'decoder' 2, 'both' 3); [12]
  use_layer_norm (the same codes); [13] max_epochs (None 0); [14] batch_size; [15] train_size (None -1); [16]
  validation_size (None -1); [17] shuffle_set_split; [18] early_stopping; [19] early_stopping_patience; [20]
  early_stopping_min_delta; [21] check_val_every_n_epoch (None 0); [22] lr; [23] weight_decay; [24] eps; [25]
  n_epochs_kl_warmup (None -1); [26] n_steps_kl_warmup (None -1); [27] max_kl_weight; [28] min_kl_weight; [29]
  warm_start; [30] random_state's low 32 bits; [31] its high 32 bits (the door's `_seed_words`); [32] the byte count
  of a model file's path (0: a plain construction; SCVI.load: the path's UTF-8 bytes follow from word 33, eight a
  word: core/cluster_member_words.mojo's layout).

COST: once per construction or load (a handful of compares); nothing per call or per fit step.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE,
)
from core.member_schema_text import schema_word_put, schema_hook_refuse
from core.cluster_member_words import member_words_append_text
# SCVI_FILE_FORMAT (the model file's format tag) moved unchanged to core/scvi_file_format.mojo (lane untangle-front,
# 2026-12-09: the front's model-format question reads it in core/archive_member_entry.mojo); imported back.
from core.scvi_file_format import SCVI_FILE_FORMAT

comptime SCVI_W_KIND = 0
comptime SCVI_W_HIDDEN = 1
comptime SCVI_W_LATENT = 2
comptime SCVI_W_LAYERS = 3
comptime SCVI_W_DROPOUT = 4
comptime SCVI_W_DISPERSION = 5
comptime SCVI_W_LIKELIHOOD = 6
comptime SCVI_W_LATENT_DIST = 7
comptime SCVI_W_OBSERVED_LIB = 8
comptime SCVI_W_ENCODE_COV = 9
comptime SCVI_W_DEEP_INJECT = 10
comptime SCVI_W_BATCH_NORM = 11
comptime SCVI_W_LAYER_NORM = 12
comptime SCVI_W_MAX_EPOCHS = 13
comptime SCVI_W_BATCH_SIZE = 14
comptime SCVI_W_TRAIN_SIZE = 15
comptime SCVI_W_VALIDATION_SIZE = 16
comptime SCVI_W_SHUFFLE = 17
comptime SCVI_W_EARLY = 18
comptime SCVI_W_PATIENCE = 19
comptime SCVI_W_MIN_DELTA = 20
comptime SCVI_W_CHECK_VAL = 21
comptime SCVI_W_LR = 22
comptime SCVI_W_WEIGHT_DECAY = 23
comptime SCVI_W_EPS = 24
comptime SCVI_W_KL_EPOCHS = 25
comptime SCVI_W_KL_STEPS = 26
comptime SCVI_W_MAX_KL = 27
comptime SCVI_W_MIN_KL = 28
comptime SCVI_W_WARM = 29
comptime SCVI_W_SEED_LO = 30
comptime SCVI_W_SEED_HI = 31
comptime SCVI_W_SOURCE = 32
#: The settings words (0 .. 31) and the whole fixed layout (with the source word).
comptime SCVI_SETTING_WORDS = 32
comptime SCVI_WORDS = 33


#: The constructor's parameters, in its order (bindings/scvi_pyapi_door.mojo:304-312 `_init_names`).
def scvi_init_names() -> List[String]:
    return [
        "n_hidden", "n_latent", "n_layers", "dropout_rate", "dispersion", "gene_likelihood", "latent_distribution",
        "use_observed_lib_size", "encode_covariates", "deeply_inject_covariates", "use_batch_norm", "use_layer_norm",
        "max_epochs", "batch_size", "train_size", "validation_size", "shuffle_set_split", "early_stopping",
        "early_stopping_patience", "early_stopping_min_delta", "check_val_every_n_epoch", "lr", "weight_decay", "eps",
        "n_epochs_kl_warmup", "n_steps_kl_warmup", "max_kl_weight", "min_kl_weight", "warm_start", "random_state",
        "device",
    ]


def scvi_dispersion_names() -> List[String]:
    return ["gene", "gene-batch", "gene-label", "gene-cell"]


def scvi_likelihood_names() -> List[String]:
    return ["zinb", "nb", "poisson"]


def scvi_latent_names() -> List[String]:
    return ["normal", "ln"]


def scvi_norm_names() -> List[String]:
    return ["none", "encoder", "decoder", "both"]


def scvi_choice_text(name: String, choices: List[String]) -> String:
    """The door's `_choice` refusal (bindings/scvi_pyapi_door.mojo:88-91)."""
    var text = String("")
    for k in range(len(choices)):  # small-loop(choices: at most four names): the refusal text
        text += ("'" if k == 0 else ", '") + choices[k] + "'"
    return "ValueError: SCVI: " + name + " must be one of " + text


# ---------------------------------------------------------------------------------------------------------------
# the settings words -> the model's descriptors (the door's `_config_words` :172-199 and fit words :580-597)


def scvi_member_config(words: List[Float64], genes: Int, batches: Int, labels: Int) -> Tuple[List[Int], List[Float64]]:
    """The model descriptor (autograd/scvi_model.mojo ScviConfig's ints and floats, in its order) of the settings
    `words` for `genes` genes and the category counts (0: counted by the fit). Batch and layer norm: 'encoder' (1)
    and 'both' (3) the encoder's, 'decoder' (2) and 'both' the decoder's (the door's :195-196)."""
    var bn = Int(words[SCVI_W_BATCH_NORM])
    var ln = Int(words[SCVI_W_LAYER_NORM])
    var ints: List[Int] = [
        genes, batches, labels,
        Int(words[SCVI_W_HIDDEN]), Int(words[SCVI_W_LATENT]), Int(words[SCVI_W_LAYERS]),
        Int(words[SCVI_W_DISPERSION]), Int(words[SCVI_W_LIKELIHOOD]), Int(words[SCVI_W_LATENT_DIST]),
        1 if words[SCVI_W_OBSERVED_LIB] != 0.0 else 0,
        1 if words[SCVI_W_ENCODE_COV] != 0.0 else 0,
        1 if words[SCVI_W_DEEP_INJECT] != 0.0 else 0,
        1 if (bn == 1 or bn == 3) else 0, 1 if (bn == 2 or bn == 3) else 0,
        1 if (ln == 1 or ln == 3) else 0, 1 if (ln == 2 or ln == 3) else 0,
    ]
    var floats: List[Float64] = [words[SCVI_W_DROPOUT]]
    return (ints^, floats^)


def scvi_member_fit_options(words: List[Float64], warm: Bool) -> Tuple[List[Int], List[Float64]]:
    """The train descriptor (ScviFitOptions' ints and floats, in its order) of the settings `words`."""
    var ints: List[Int] = [
        Int(words[SCVI_W_MAX_EPOCHS]), Int(words[SCVI_W_BATCH_SIZE]),
        Int(words[SCVI_W_SEED_LO]), Int(words[SCVI_W_SEED_HI]),
        1 if words[SCVI_W_SHUFFLE] != 0.0 else 0,
        Int(words[SCVI_W_KL_EPOCHS]), Int(words[SCVI_W_KL_STEPS]),
        1 if words[SCVI_W_EARLY] != 0.0 else 0,
        Int(words[SCVI_W_PATIENCE]), Int(words[SCVI_W_CHECK_VAL]),
        1 if warm else 0,
    ]
    var floats: List[Float64] = [
        words[SCVI_W_LR], words[SCVI_W_WEIGHT_DECAY], words[SCVI_W_EPS], words[SCVI_W_MIN_KL], words[SCVI_W_MAX_KL],
        words[SCVI_W_MIN_DELTA], words[SCVI_W_TRAIN_SIZE], words[SCVI_W_VALIDATION_SIZE],
    ]
    return (ints^, floats^)


# ---------------------------------------------------------------------------------------------------------------
# the door's checks over core values (a saved file's settings)


def scvi_value_int(v: SchemaValue, name: String, low: Int) raises -> Int:
    """The door's `_int` (:57-64): an int, never a bool, at least `low`."""
    if v.kind != SCHEMA_VALUE_INT:
        raise Error("TypeError: SCVI: " + name + " must be an integer")
    var x = Int(v.integer)
    if x < low:
        raise Error("ValueError: SCVI: " + name + " must be >= " + String(low))
    return x


def scvi_value_opt_int(v: SchemaValue, name: String, low: Int, none: Int) raises -> Int:
    """The door's `_opt_int` (:67-70)."""
    if v.kind == SCHEMA_VALUE_NONE:
        return none
    return scvi_value_int(v, name, low)


def scvi_value_float(v: SchemaValue, name: String) raises -> Float64:
    """The door's `_float` (:73-78): an int or a float, never a bool."""
    if v.kind != SCHEMA_VALUE_INT and v.kind != SCHEMA_VALUE_FLOAT:
        raise Error("TypeError: SCVI: " + name + " must be a number")
    return v.number


def scvi_value_truthy(v: SchemaValue) -> Bool:
    """Python's truth of a saved scalar (`Bool(py=...)` in the door)."""
    if v.kind == SCHEMA_VALUE_NONE:
        return False
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.byte_length() > 0
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_BOOL:
        return v.integer != 0
    return v.number != 0.0


def scvi_value_choice(v: SchemaValue, name: String, choices: List[String]) raises -> Int:
    """The door's `_choice` (:81-91)."""
    if v.kind == SCHEMA_VALUE_TEXT:
        for k in range(len(choices)):  # small-loop(choices: at most four names)
            if v.text == choices[k]:
                return k
    raise Error(scvi_choice_text(name, choices))


def scvi_setting_word(name: String, v: SchemaValue, mut words: List[Float64]) raises:
    """One saved setting into its NEW word with the door's check and text (module note). `device` packs nothing (a
    state's column is its library's). An unknown name is the caller's to refuse."""
    if name == "n_hidden":
        words[SCVI_W_HIDDEN] = Float64(scvi_value_int(v, name, 1))
    elif name == "n_latent":
        words[SCVI_W_LATENT] = Float64(scvi_value_int(v, name, 1))
    elif name == "n_layers":
        words[SCVI_W_LAYERS] = Float64(scvi_value_int(v, name, 1))
    elif name == "dropout_rate":
        words[SCVI_W_DROPOUT] = scvi_value_float(v, name)
    elif name == "dispersion":
        words[SCVI_W_DISPERSION] = Float64(scvi_value_choice(v, name, scvi_dispersion_names()))
    elif name == "gene_likelihood":
        if v.kind == SCHEMA_VALUE_TEXT and v.text == "normal":
            raise Error("ValueError: SCVI: gene_likelihood='normal' (scvi-tools' Gaussian likelihood) is not "
                        + "supported; use 'zinb', 'nb' or 'poisson'")
        words[SCVI_W_LIKELIHOOD] = Float64(scvi_value_choice(v, name, scvi_likelihood_names()))
    elif name == "latent_distribution":
        words[SCVI_W_LATENT_DIST] = Float64(scvi_value_choice(v, name, scvi_latent_names()))
    elif name == "use_observed_lib_size":
        words[SCVI_W_OBSERVED_LIB] = 1.0 if scvi_value_truthy(v) else 0.0
    elif name == "encode_covariates":
        words[SCVI_W_ENCODE_COV] = 1.0 if scvi_value_truthy(v) else 0.0
    elif name == "deeply_inject_covariates":
        words[SCVI_W_DEEP_INJECT] = 1.0 if scvi_value_truthy(v) else 0.0
    elif name == "use_batch_norm":
        words[SCVI_W_BATCH_NORM] = Float64(scvi_value_choice(v, name, scvi_norm_names()))
    elif name == "use_layer_norm":
        words[SCVI_W_LAYER_NORM] = Float64(scvi_value_choice(v, name, scvi_norm_names()))
    elif name == "max_epochs":
        words[SCVI_W_MAX_EPOCHS] = Float64(scvi_value_opt_int(v, name, 1, 0))
    elif name == "batch_size":
        words[SCVI_W_BATCH_SIZE] = Float64(scvi_value_int(v, name, 1))
    elif name == "train_size":
        words[SCVI_W_TRAIN_SIZE] = -1.0 if v.kind == SCHEMA_VALUE_NONE else scvi_value_float(v, name)
    elif name == "validation_size":
        words[SCVI_W_VALIDATION_SIZE] = -1.0 if v.kind == SCHEMA_VALUE_NONE else scvi_value_float(v, name)
    elif name == "shuffle_set_split":
        words[SCVI_W_SHUFFLE] = 1.0 if scvi_value_truthy(v) else 0.0
    elif name == "early_stopping":
        words[SCVI_W_EARLY] = 1.0 if scvi_value_truthy(v) else 0.0
    elif name == "early_stopping_patience":
        words[SCVI_W_PATIENCE] = Float64(scvi_value_int(v, name, 1))
    elif name == "early_stopping_min_delta":
        words[SCVI_W_MIN_DELTA] = scvi_value_float(v, name)
    elif name == "check_val_every_n_epoch":
        words[SCVI_W_CHECK_VAL] = Float64(scvi_value_opt_int(v, name, 1, 0))
    elif name == "lr":
        words[SCVI_W_LR] = scvi_value_float(v, name)
    elif name == "weight_decay":
        words[SCVI_W_WEIGHT_DECAY] = scvi_value_float(v, name)
    elif name == "eps":
        words[SCVI_W_EPS] = scvi_value_float(v, name)
    elif name == "n_epochs_kl_warmup":
        words[SCVI_W_KL_EPOCHS] = Float64(scvi_value_opt_int(v, name, 0, -1))
    elif name == "n_steps_kl_warmup":
        words[SCVI_W_KL_STEPS] = Float64(scvi_value_opt_int(v, name, 0, -1))
    elif name == "max_kl_weight":
        words[SCVI_W_MAX_KL] = scvi_value_float(v, name)
    elif name == "min_kl_weight":
        words[SCVI_W_MIN_KL] = scvi_value_float(v, name)
    elif name == "warm_start":
        words[SCVI_W_WARM] = 1.0 if scvi_value_truthy(v) else 0.0
    elif name == "random_state":
        var seed = scvi_value_int(v, name, 0)
        words[SCVI_W_SEED_LO] = Float64(seed & 0xFFFFFFFF)
        words[SCVI_W_SEED_HI] = Float64((seed >> 32) & 0xFFFFFFFF)


def scvi_default_words() -> List[Float64]:
    """The constructor's defaults as NEW words (bindings/mojolearn/_scvi.py:145-152): the words a saved file's
    settings are written over (Python's set_state merges the saved settings over the estimator's own)."""
    var words = List[Float64](length=SCVI_WORDS, fill=0.0)
    words[SCVI_W_HIDDEN] = 128.0
    words[SCVI_W_LATENT] = 10.0
    words[SCVI_W_LAYERS] = 1.0
    words[SCVI_W_DROPOUT] = 0.1
    words[SCVI_W_OBSERVED_LIB] = 1.0
    words[SCVI_W_DEEP_INJECT] = 1.0
    words[SCVI_W_BATCH_NORM] = 3.0
    words[SCVI_W_BATCH_SIZE] = 128.0
    words[SCVI_W_TRAIN_SIZE] = -1.0
    words[SCVI_W_VALIDATION_SIZE] = -1.0
    words[SCVI_W_SHUFFLE] = 1.0
    words[SCVI_W_PATIENCE] = 45.0
    words[SCVI_W_LR] = 1e-3
    words[SCVI_W_WEIGHT_DECAY] = 1e-6
    words[SCVI_W_EPS] = 0.01
    words[SCVI_W_KL_EPOCHS] = 400.0
    words[SCVI_W_KL_STEPS] = -1.0
    words[SCVI_W_MAX_KL] = 1.0
    return words^


# ---------------------------------------------------------------------------------------------------------------
# the named constructor SCVI.load(dir_path, adata=None, *, prefix=None, device=None)


def scvi_model_path(directory: String, prefix: String) -> String:
    """`os.path.join(os.fspath(dir_path), prefix + "model.npz")` (the door's `_state_file`, :420-426): an absolute
    file name stands alone, an empty directory adds nothing, else one separator unless the directory ends in one."""
    var name = prefix + "model.npz"
    if name.startswith("/") or directory.byte_length() == 0:
        return name^
    if directory.endswith("/"):
        return directory + name
    return directory + "/" + name


def scvi_load_path_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                        validate: Bool) raises:
    """SCVI.load's `prefix` (spec C16; the hook sits on `prefix` so that `adata`'s refusal, the door's first check,
    comes before it, :468-470): the door's `_state_file` (:420-426): a prefix that is not a str or None is refused
    ("TypeError: SCVI: prefix must be a str or None"); the model file's path, `dir_path` (two params earlier: C58 read
    it as a non-empty text) joined with `<prefix>model.npz`, packed as its byte count in word 32 and its UTF-8 bytes
    from word 33 (module note). The member's NEW reads the file (autograd/scvi_member.mojo `_load_file`)."""
    var prefix = String("")
    ref value = finals[at]
    if value.kind == SCHEMA_VALUE_TEXT:
        prefix = value.text.copy()
    elif value.kind != SCHEMA_VALUE_NONE:
        _ = schema_hook_refuse(validate, "TypeError: SCVI: prefix must be a str or None")
        return
    if at < 2 or finals[at - 2].kind != SCHEMA_VALUE_TEXT:
        _ = schema_hook_refuse(validate, "TypeError: expected str, bytes or os.PathLike object, not NoneType")
        return
    var path = scvi_model_path(finals[at - 2].text, prefix)
    schema_word_put(words, SCVI_W_SOURCE, Float64(path.byte_length()))
    if len(words) > SCVI_WORDS:
        words.resize(SCVI_WORDS, 0.0)
    member_words_append_text(words, path)
