# SPDX-License-Identifier: Apache-2.0
"""The neural estimators' rows of the digest field tables (`_digest_fields`,
which holds the mechanism and says what each table means): the MLPs, the
recurrent models and Sequential. Entered once, at the import of the first of
`_x_sequence_mlp`, `_x_sequence_rnn`, `_x_sequence_model`; moved verbatim from
`_digest_fields.py` (lane py-tables-1, 2026-11-28). The MLPs' validation row
(`_sk_validate`: the X finiteness scan runs there) is entered here too.
Lane covn-digest (2026-12-01) added the standalone layers (LayerNorm, MoEBlock,
the CNN layers: also imported by `_x_sequence_norm`, `_x_sequence_moe`,
`_cnn_layers`) and the byte language models' own walk."""
from . import _digest_fields, _sk_validate

EXTRA_BY_NAME = {
    "_BaseMLP": ("_y_1d",),
    # recurrent models: the weights are the public flat block `params_` (bindings/xseq_neural_native_door.mojo)
    "_RecurrentBase": ("_y_1d",),
    # Sequential: the weights are the public flat block `params_`; the layer list decides what they mean
    # (bindings/sequential_description_unpack.mojo: one tuple of codes and sizes per layer); predict and
    # predict_proba also read the loss the model was fitted with (`_fit_loss`: logits -> labels or
    # probabilities) and whether y was 1-D (`_y_1d`: the answer's shape), bindings/sequential_admission_door.mojo
    # `_read_fields_full`. Not listed: the optimizer and row-order state (`_fit_state`, `_curve`, `_fit_batch`,
    # `_fit_shuffle`, `_target`), which only `fit(..., resume=True)` reads (TRAINING_EXTRA_BY_NAME).
    "Sequential": ("_layers", "_sample_shape", "_fit_loss", "_y_1d"),
}

PARAMS_BY_NAME = {
    # SCVI (lane verify-new-api, 2026-12-02: it gained `digest_`): the network the flat `params_` block belongs to
    # and how its answers read it (providers/python/scvi_pyapi_door.mojo builds ScviConfig from these words; the
    # length of `params_` alone does not say). The training settings (epochs, batch size, splits, optimizer, KL
    # warm-up, early stopping, random_state) are not listed: their effect is in `params_`.
    "SCVI": ("n_hidden", "n_latent", "n_layers", "dispersion", "gene_likelihood",
             "latent_distribution", "use_observed_lib_size", "encode_covariates", "deeply_inject_covariates",
             "use_batch_norm", "use_layer_norm"),
    # the hidden layers' activation (the fitted weights do not say which one predict applies)
    "_BaseMLP": ("activation",),
    # the recurrent network the flat `params_` block belongs to (its length alone does not say), and the
    # plain RNN's activation (bindings/xseq_neural_native_door.mojo); `predict_chunk` only tiles predict
    # and (lane rnn-parity) the head's reading of it: `output` (final state or every step) and `bidirectional`
    "_RecurrentBase": ("hidden_size", "num_layers", "output", "bidirectional"),
    "RNNClassifier": ("hidden_size", "num_layers", "nonlinearity", "output", "bidirectional"),
    "RNNRegressor": ("hidden_size", "num_layers", "nonlinearity", "output", "bidirectional"),
    # lane covn-digest (2026-12-01): the standalone layers. Built, not fitted: their answers are decided by the
    # weights and the architecture words the weights' shapes do not carry (stored under these instance field names).
    # LayerNorm (bindings/sequence_layers_native_door.mojo `seqln_initialize`): the weight and bias (None without
    # elementwise_affine / bias, then left out), the trailing shape and eps. Not hashed: `weight_grad`, `bias_grad`
    # (the last backward's gradients), `_x`, `_stats` (the last forward's input and kept statistics).
    "LayerNorm": ("weight", "bias", "normalized_shape", "eps"),
    # MoEBlock (bindings/sequence_moe_native_door.mojo `_initialize`, `_load`): the router and the experts' weights,
    # the dimensions D (hidden), F (intermediate), E (experts), k (top_k) and the top-k renormalization. Not hashed:
    # `_routing` (the last forward's routing), `_wdev` / `_wver` (the device copies and their version word).
    "MoEBlock": ("router", "gate_up_proj", "down_proj", "D", "F", "E", "k", "norm_topk_prob"),
    # The CNN layers (python/mojolearn/_cnn_layers.py; bindings/xcnn_conv_native_door.mojo, xcnn_bn_native_door.mojo,
    # xcnn_pool_native_door.mojo). Their learned arrays are public fields (`weight_`, `bias_`, `running_mean_`,
    # `running_var_`, hashed by rule 3); these are the words the arrays' shapes do not carry. Also entered for a layer
    # inside a layered model (BasicBlock's `conv1`, CNNClassifier's `layers_`: bindings/fitted_digest_door.mojo).
    # Not listed: `random_state` (Conv2d, BasicBlock: it only draws the initial weights, which are hashed), BatchNorm's
    # `momentum` (it steers the running statistics' update, which are hashed), and `numeric_mode` / `device`.
    "Conv2d": ("in_channels", "out_channels", "kernel_size", "stride", "padding", "dilation", "groups", "bias",
               "padding_mode", "input_shape"),
    # MaxPool2d, AvgPool2d, MaxPool1d, AvgPool1d (the class name tells max from average and 1-D from 2-D)
    "_Pool2d": ("kernel_size", "stride", "padding", "dilation", "ceil_mode", "count_include_pad", "divisor_override",
                "input_shape"),
    # BatchNorm2d and BatchNorm1d: `training` decides whether the batch's or the running statistics normalize
    "BatchNorm2d": ("eps", "affine", "track_running_stats", "training", "input_shape"),
    # the mask is drawn from `random_state` and the call count (`calls_`, its training_digest_ below)
    "Dropout2d": ("p", "random_state", "training", "input_shape"),
    # AdaptiveAvgPool2d, AdaptiveMaxPool2d
    "_AdaptivePool": ("output_size", "input_shape"),
    # BasicBlock: its sublayers (each entered as a layer: its weights, statistics and words) and its mode
    "BasicBlock": ("conv1", "bn1", "conv2", "bn2", "downsample", "training", "input_shape"),
}

#: lane covn-digest (2026-12-01): the public names a layer writes on a call that are not what it answers with.
#: MoEBlock's backward stores the weight gradients under public names (`router_grad_`, `gate_up_proj_grad_`,
#: `down_proj_grad_`): hashed, `digest_` would move across a backward that changes no weight.
CALL_RECORDS_BY_NAME = {
    "MoEBlock": ("router_grad_", "gate_up_proj_grad_", "down_proj_grad_"),
    # Dropout2d's forward counter (bindings/xcnn_pool_native_door.mojo): a counter, so it is in training_digest_
    # (TRAINING_EXTRA_BY_NAME), never in digest_.
    # lane verify-fix (2026-12-04): every CNN layer's first call writes `numerical_profile_` and `numeric_mode_`
    # (bindings/xcnn_common_door.mojo `_xcnn_mode_records`: the arithmetic version and the mode the layer ran, kept
    # so a reload cannot switch versions): records of the call, not what the layer answers with. Hashed, `digest_`
    # moved across the first forward of a layer built and not yet called (generic-digest-sequence on the CPU verify
    # smoke of e548b8bab7: the pools, the adaptive pools, Conv2d and Conv1d). One entry per declared base: the
    # native lookup takes a class's nearest entry, so Dropout2d's row repeats them. Bits change: digest_ of the
    # CNN layers (and of a model that enters them), every column together.
    "Dropout2d": ("calls_", "numerical_profile_", "numeric_mode_"),
    "Conv2d": ("numerical_profile_", "numeric_mode_"),
    "_Pool2d": ("numerical_profile_", "numeric_mode_"),
    "_AdaptivePool": ("numerical_profile_", "numeric_mode_"),
    "BatchNorm2d": ("numerical_profile_", "numeric_mode_"),
    "BasicBlock": ("numerical_profile_", "numeric_mode_"),
}

#: (The six recurrent estimators' rows below.) The recurrent estimators' private training state (bindings/xseq_neural_native_door.mojo): the optimizer's three
#: buffers and counters partial_fit continues from, and the batch source part a streamed partial_fit continues at
#: (the consumed position with the source's binding words). Only a resumed fit reads either.
#: class name -> private training fields: state that only a resumed fit reads.
TRAINING_EXTRA_BY_NAME = {
    # bindings/sequential_execution_pack.mojo: the optimizer and row-order counters, the curve buffer, the
    # batch size, shuffle flag and target code of the fit (sequential_checkpoint_door.mojo writes them)
    "Sequential": ("_fit_state", "_curve", "_fit_batch", "_fit_shuffle", "_target",
                   # nn-blocks-pgseq: compile's parameter groups as the fit resolved them (per-tensor table)
                   "_param_groups"),
    "MLPRegressor": ("_optimizer_state_",),
    "MLPClassifier": ("_optimizer_state_",),
    "LSTMRegressor": ("_optimizer_state_", "_source_state_", "_stream_monitor_"),
    "LSTMClassifier": ("_optimizer_state_", "_source_state_", "_stream_monitor_"),
    "GRURegressor": ("_optimizer_state_", "_source_state_", "_stream_monitor_"),
    "GRUClassifier": ("_optimizer_state_", "_source_state_", "_stream_monitor_"),
    "RNNRegressor": ("_optimizer_state_", "_source_state_", "_stream_monitor_"),
    "RNNClassifier": ("_optimizer_state_", "_source_state_", "_stream_monitor_"),
    # lane covn-digest (2026-12-01): the forward count Dropout2d's next mask continues from
    "Dropout2d": ("calls_",),
}

#: lane covn-digest (2026-12-01): the byte language models, whose state is in a native owner the shared walk cannot
#: read (bindings/byte_lm_trainer_native_door.mojo `_trainer_digest`, `byte_lm_model_digest`).
OWN_WALK_BY_NAME = {
    "SmallByteLanguageModelTrainer": "`parameters` (float32) and `shape` (the nine model dimensions and the "
                                     "chunked-head word); training_digest_: `completed_steps`, `m`, `v`",
    "LanguageModelInference": "the trainer's digest_ walk over its float32 parameters and shape (one digest for a "
                              "trained model and its CPU inference)",
}

_digest_fields.rows(EXTRA_BY_NAME=EXTRA_BY_NAME, PARAMS_BY_NAME=PARAMS_BY_NAME,
                    TRAINING_EXTRA_BY_NAME=TRAINING_EXTRA_BY_NAME, CALL_RECORDS_BY_NAME=CALL_RECORDS_BY_NAME,
                    OWN_WALK_BY_NAME=OWN_WALK_BY_NAME)
_sk_validate.rows(scans_x_here=("MLPClassifier", "MLPRegressor"))
