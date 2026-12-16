# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SCVI's settings in core (lane nn-scvi, 2026-12-07): autograd/scvi_schema.mojo (the NEW words -> the model and train
descriptors, the door's per-setting checks, the model file's path) against the door's own words, read from its
source (bindings/scvi_pyapi_door.mojo; file:line beside each check). No data, no kernel.

  * the constructor's defaults give the door's descriptor: hidden 128, latent 10, one layer, batch norm in the
    encoder and the decoder ('both'), no layer norm, dropout 0.1 (`_config_words` :172-199, _scvi.py:145-152).
  * use_batch_norm 'encoder' is the encoder's only, 'decoder' the decoder's only (:195).
  * the train descriptor's order and None codes: max_epochs None 0, the seed's two halves at 2 and 3,
    n_epochs_kl_warmup 400, n_steps_kl_warmup None -1, check_val_every_n_epoch None 0 (:580-597).
  * random_state 2^33 + 5 is the halves 5 and 2 (`_seed_words` :202-204).
  * a float n_hidden and gene_likelihood='normal' are refused in the door's words (:57-60, :178-183).
  * the model file's path is `os.path.join(dir, prefix + "model.npz")` (`_state_file` :420-426).
"""
from checks.native_tests.testsuite_cases import require
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT
from scvi.scvi_schema import (
    scvi_default_words, scvi_member_config, scvi_member_fit_options, scvi_setting_word, scvi_model_path,
    SCVI_W_BATCH_NORM, SCVI_W_SEED_LO, SCVI_W_SEED_HI,
)


def _int(x: Int) -> SchemaValue:
    var v = SchemaValue(SCHEMA_VALUE_INT, Float64(x), String(""))
    v.integer = Int64(x)
    return v^


def _refused(name: String, value: SchemaValue, want: String) raises:
    var words = scvi_default_words()
    var got = String("")
    try:
        scvi_setting_word(name, value, words)
    except error:
        got = String(error)
    require(got == want, name + ": refused with '" + got + "', want '" + want + "'")


def run_checks() raises:
    var words = scvi_default_words()
    var cw = scvi_member_config(words, 3, 1, 1)
    var want: List[Int] = [3, 1, 1, 128, 10, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0]
    require(len(cw[0]) == len(want), "the model descriptor has " + String(len(cw[0])) + " words, not 16")
    for k in range(len(want)):  # small-loop(the descriptor's 16 words)
        require(cw[0][k] == want[k], "model word " + String(k) + " is " + String(cw[0][k]) + ", want " + String(want[k]))
    require(len(cw[1]) == 1 and cw[1][0] == 0.1, "the dropout word is not dropout_rate 0.1")
    words[SCVI_W_BATCH_NORM] = 1.0
    cw = scvi_member_config(words, 3, 1, 1)
    require(cw[0][12] == 1 and cw[0][13] == 0, "use_batch_norm='encoder' is not the encoder's only")
    words[SCVI_W_BATCH_NORM] = 2.0
    cw = scvi_member_config(words, 3, 1, 1)
    require(cw[0][12] == 0 and cw[0][13] == 1, "use_batch_norm='decoder' is not the decoder's only")
    var fw = scvi_member_fit_options(scvi_default_words(), False)
    var fwant: List[Int] = [0, 128, 0, 0, 1, 400, -1, 0, 45, 0, 0]
    for k in range(len(fwant)):  # small-loop(the train descriptor's 11 words)
        require(fw[0][k] == fwant[k], "train word " + String(k) + " is " + String(fw[0][k]) + ", want "
                + String(fwant[k]))
    require(fw[1][0] == 1e-3 and fw[1][6] == -1.0 and fw[1][7] == -1.0, "lr / train_size / validation_size words")
    var seeded = scvi_default_words()
    scvi_setting_word("random_state", _int((1 << 33) + 5), seeded)
    require(seeded[SCVI_W_SEED_LO] == 5.0 and seeded[SCVI_W_SEED_HI] == 2.0, "random_state 2^33 + 5's halves")
    _refused("n_hidden", SchemaValue(SCHEMA_VALUE_FLOAT, 1.5, String("")), "TypeError: SCVI: n_hidden must be an integer")
    _refused("gene_likelihood", SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("normal")),
             "ValueError: SCVI: gene_likelihood='normal' (scvi-tools' Gaussian likelihood) is not supported; use "
             + "'zinb', 'nb' or 'poisson'")
    _refused("n_latent", _int(0), "ValueError: SCVI: n_latent must be >= 1")
    require(scvi_model_path("d", "") == "d/model.npz", "the path of dir 'd'")
    require(scvi_model_path("d/", "p_") == "d/p_model.npz", "the path of dir 'd/' and prefix 'p_'")
    require(scvi_model_path("", "") == "model.npz", "the path of an empty dir")
