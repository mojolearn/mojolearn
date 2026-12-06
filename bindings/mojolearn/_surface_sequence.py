"""THE SEQUENCE LANE'S HOST SURFACE FRAGMENT.

Owned by the `sequence` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The names this lane may declare are its own:

  GPU_BINDINGS          ("_mojolearn_x_sequence",) once bindings/build_x_sequence.sh builds
                        it; every packaging list then carries it
                        (`host_surface.py --expansion-gpu-bindings`)
  FAMILIES              (dict(family="x_sequence", binding="_mojolearn_x_sequence_host",
                        routes="_mojolearn_x_sequence", ...),), the same keys as a
                        family in host_surface.FAMILIES
  TRAINING_LANE_NAMES   {lane: "the name the docs use"} for the family's training_lanes
  PUBLIC_PENDING_LANES  {lane: "no reference"} until a release record admits it
"""
GPU_BINDINGS = ("_mojolearn_x_sequence",)
FAMILIES = (
    dict(
        family="x_sequence",
        binding="_mojolearn_x_sequence_host",
        routes="_mojolearn_x_sequence",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("sequence-lstm", "sequence-gru", "sequence-rmsprop", "sequence-adagrad",
                        "sequence-autoarima", "sequence-stl", "sequence-var",
                        "sequence-mlp-classifier-partial", "sequence-mlp-regressor-partial",
                        "sequence-mlp", "sequence-rnn", "sequence-lion",
                        "sequence-adafactor", "sequence-adafactor-maximize", "sequence-lamb",
                        "sequence-adamax", "sequence-nadam",
                        "sequence-lr-schedulers", "sequence-layernorm",
                        "sequence-theta", "sequence-croston",
                        "sequence-ets", "sequence-garch",
                        "sequence-prophet", "sequence-moe",
                        # lane tape-verify (2026-10-21): one seeded step through the autograd tape
                        "sequence-tape-sequential", "sequence-tape-program",
                        # lane seq-blocks-3 (2026-11-22): the Sequential sequence-block baselines, one seeded step
                        "sequence-blocks-cnn1d", "sequence-blocks-resnet1d", "sequence-blocks-inceptiontime",
                        "sequence-blocks-gru-lengths", "sequence-blocks-lstm-lengths",
                        # lane neural-blocks-3 (2026-11-22): models composed from the public layers
                        "sequence-composed-transformer", "sequence-composed-mamba1",
                        "sequence-composed-mamba2", "sequence-composed-mamba3",
                        "sequence-composed-recurrent",
                        "sequence-composed-conv1d",
                        # lane nn-losses (2026-11-23): one seeded step per added loss
                        "sequence-composed-losses",
                        "sequence-composed-losses-3",  # lane p090n-optim
                        "sequence-composed-losses-4",  # lane p090n-loss2
                        # lane nn-losses-2 (2026-11-23): log_softmax with nll / kl_div, and ctc
                        "sequence-composed-log-softmax-ctc",
                        # nn-recurrent begin (tools/identity_lanes/nn_recurrent.py)
                        "sequence-blocks-bigru-lengths", "sequence-blocks-bilstm",
                        "sequence-projected-lstm", "sequence-blocks-projected-lstm",
                        # nn-recurrent end
                        # lane rnn-parity-D (2026-11-25): the recurrent estimators' options (tools/identity_lanes/rnn_parity.py)
                        "sequence-rnn-weighted-steps", "sequence-rnn-bidi-options",
                        # lane rnn-step-bits (2026-11-25): step() equals the whole pass at every input width
                        "sequence-rnn-step-widths",
                        # lane rnn-review-fixes (2026-11-25): lengths checked before the class histogram, labels of padded steps
                        "sequence-rnn-padding-labels",
                        # lane w3i11-endpoints (2026-11-25): partial_fit and step on the other recurrent estimators
                        "sequence-rnn-partial-step",
                        # nn-attention begin: classic attention models (tools/identity_lanes/nn_attention.py)
                        "sequence-attention-encoder", "sequence-attention-cross",
                        # nn-attention end
                        # nn-conv begin
                        "sequence-nnconv-transpose", "sequence-nnconv-pools", "sequence-nnconv-pads", "sequence-nnconv-upsample", "sequence-nnconv-shuffle",
                        # nn-conv end
                        # nn-activations begin
                        "sequence-composed-activations",
                        # nn-activations end
                        # nn-extra: relu6 .. glu (tools/identity_lanes/nn_activations.py)
                        "sequence-composed-activations-2",
                        # p090n-step: train_step, loss_and_grads, apply_gradients, forward (tools/identity_lanes/nn_step.py)
                        "sequence-composed-train-step", "sequence-composed-train-step-ce",
                        # p090n-resident: the training session and train_steps (tools/identity_lanes/nn_resident.py)
                        "sequence-composed-train-steps",
                        # p090n-blocks: the fused blocks as layers, one seeded step (tools/identity_lanes/nn_block_kinds.py)
                        "sequence-composed-blocks", "sequence-composed-mamba1-block", "sequence-composed-mamba2-block",
                        # p090n-kinds2: MoEBlock's block as a layer, one seeded step (tools/identity_lanes/nn_kinds2.py)
                        "sequence-composed-moe",
                        # nf-leftovers-2: the graph and spectral convolutions as layers (tools/identity_lanes/nn_graph_kinds.py)
                        "sequence-composed-graph", "sequence-composed-spectral",
                        # cov-neural: the fitted-state members, digests, pickled copy, next_tokens (tools/identity_lanes/nn_cov_state.py)
                        "sequence-composed-state",
                        # cov-neural (sub-lanes covn-act, covn-spatial): activations as their own layers, 2-D pads under a gradient
                        "sequence-composed-cov-act", "sequence-composed-pads2d-grad",
                        # p090n-bytelm: LanguageModel, evaluate, next_tokens (tools/identity_lanes/nn_language_model.py)
                        "sequence-language-model",
                        # nn-norms begin: group and instance norm models, one seeded step
                        "sequence-norms-resnet1d-gn", "sequence-norms-instance",
                        # nn-norms end
                        # lane nn-optim begin (2026-11-23): Sequential.compile's rmsprop, adagrad, lamb and schedules
                        "sequence-optim-rmsprop", "sequence-optim-adagrad", "sequence-optim-lamb", "sequence-optim-adafactor",
                        "sequence-optim-nadam-radam", "sequence-optim-adamax-adadelta",  # lane p090n-optim
                        # lane nn-optim end
                        # nn-conv3d begin
                        "sequence-composed-conv3d", "sequence-composed-pool3d",
                        # nn-conv3d end
                        # nn-unet-2 begin (tools/identity_lanes/nn_unet.py): UNet under dice and dice_ce
                        "sequence-composed-unet",
                        # nn-unet-2 end
                        # fp16-infer-1 begin (tools/identity_lanes/nn_autocast.py): fp16 autocast inference
                        "sequence-autocast-unet", "sequence-autocast-dense", "sequence-autocast-conv1d", "sequence-autocast-conv3d",
                        "sequence-autocast-sliding-window",  # fp16-infer-2
                        "sequence-resident-weights",  # fp16-storage-1
                        # fp16-infer-1 end
                        # nn-layers-3d begin (tools/identity_lanes/nn_layers3d.py)
                        "sequence-composed-conv-transpose3d", "sequence-composed-upsample3d",
                        "sequence-composed-layer-objects", "sequence-composed-unet3d",
                        # nn-layers-3d end
                        # nn-3d-infer begin (tools/identity_lanes/nn_3d_infer.py)
                        "sequence-composed-3d-flip", "sequence-sliding-window",
                        # nn-3d-infer end
                        # fft-3: AFNO2D as a Sequential layer (tools/identity_lanes/spectral_ops.py)
                        "sequence-composed-afno2d",
                        # lane verify-coverage-audit (2026-10-21): MoEBlock.backward,
                        # Sequential export/load/predict, import_model
                        "sequence-moe-backward", "sequence-export-roundtrip",
                        "sequence-onnx-import", "sequence-program-save-load",
                        "sequence-device-tensor",
                        # lane untangle-1 (2026-11-29): the import_model operator lanes of onnx-ops-4 and onnx-ops-5
                        # (tools/identity_lanes/onnx_import_ops.py, onnx_ops_5.py), CPU column like sequence-onnx-import
                        "sequence-onnx-import-ops", "sequence-onnx-import-readers",
                        # Native device-parameter updates and consumed state;
                        # references remain pending until actual column runs.
                        "sequence-adafactor-device", "sequence-lamb-device",
                        # lane verify-coverage-owed (2026-10-21): state_dict and
                        # load_state_dict of the sequence optimizers
                        "sequence-optimizer-state",
                        # lane verify-gaps-20261022: the functional layer_norm_backward
                        "sequence-layernorm-backward",
                        # lane verify-coverage-20261024: DynamicTheta and OptimizedTheta
                        # (tools/identity_lanes/public_gap_methods.py)
                        "public-theta-variants",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        "check-generic-sequence",
                        "fn-layer-norm-backward",
                        "fn-layer-norm-forward",
                        "generic-attrs-sequence",
                        "generic-digest-sequence",
                        "generic-params-sequence",
                        "generic-pickle-sequence",
                        "m-autoarima-predict",
                        "m-prophet-add-seasonality",
                        "nn-ep-layernorm",
                        "nn-ep-moe",
                        "nn-ep-rnn-state",
                        "nn-ep-sequential-conv",
                        "nn-ep-sequential-dense",
                        "nn-ep-sequential-lm",
                        "nn-pg-imported-program",
                        "nn-pg-program-decode",
                        "nn-pg-session-blocks",
                        # lane rnn-parity-B (2026-11-25): the per-step weighted model on ops.Session
                        "ops-per-step-weighted-embedding",
                        # lane rnn-parity-c: the loss fold's num/den (w3-integrate-10: held in host_surface but never covered)
                        "ops-loss-fold-num-den",
                        "nn-tr-schedules",
                        "nn-tr-seqopt-state",
                        # nn-blocks-scan begin: Session.scan over a captured cell (tools/identity_lanes/nn_scan.py)
                        "ops-scan-cell",
                        # nn-blocks-scan end
                        "public-theta-variants-forecast",
                        "sequence-croston-forecast",
                        "sequence-ets-forecast",
                        "sequence-theta-forecast",
                        # nn-blocks-pg begin: ops.Session optimizer parameter groups (tools/identity_lanes/nn_pg.py)
                        "ops-param-groups", "ops-param-groups-program-fit", "training-param-groups",
                        # nn-blocks-pg end
                        # nn-blocks-scatter begin: ops.Session scatter_add and segment reductions
                        "ops-scatter-segment",
                        # nn-blocks-scatter end
                        # nn-blocks-pgseq begin: Sequential.compile param_groups (tools/identity_lanes/nn_pgseq.py)
                        # training-param-groups-device is one-sided (missing cpu): held 'no cpu route' in
                        # host_surface, so not covered here (w3-integrate-10)
                        "sequential-param-groups",
                        # nn-blocks-pgseq end
                        # nn-blocks-qkv / nn-blocks-cbw (w3-integrate-10: the two lanes were registered in
                        # tools/identity_lanes but never declared here, so verify read them UNDECLARED)
                        "ops-attention-qkv", "nn-cbw-custom-vjp",
                        "nn-gradcheck",  # p090n-gradcheck: ops.gradcheck, the whole check native
                        "ops-batch-source-resume",  # batch-source (tools/identity_lanes/batch_source.py)
                        # session-ops-verify begin: the composed-model cases (tools/identity_lanes/composed_cases.py)
                        "ops-composed-cases",
                        # session-ops-verify end
                        # session-ops-resize begin: Session interpolate, pixel (un)shuffle, pad modes
                        "ops-resize",
                        # session-ops-resize end
                        # session-ops-conv begin: Sequential's convolutions as Session ops (tools/identity_lanes/session_ops_conv.py)
                        "ops-conv-layers",
                        # session-ops-conv end
                        # session-ops-pool begin: Session pools (tools/identity_lanes/session_ops_pool.py)
                        "ops-pool-window", "ops-pool-adaptive",
                        # session-ops-pool end
                        # session-ops-rest begin: Sequential's layers as Session ops (tools/identity_lanes/session_ops_rest.py)
                        "ops-public-tensor-math", "ops-public-control-graph",
                        "ops-layer-norms", "ops-layer-activations", "ops-layer-attention",
                        "ops-layer-losses", "ops-layer-ctc", "ops-layer-ssm",
                        # lane w3i11-endpoints (2026-11-25): topk, gather, logsumexp, sequence_mask, checkpoint
                        "ops-select-reduce",
                        # session-ops-rest end
                        # scvi-1 begin: lgamma, digamma, randn_like, NB / ZINB / Poisson log-likelihoods (tools/identity_lanes/special_ops.py)
                        "ops-special-count",
                        # scvi-1 end
                        # nn-3d-infer begin (tools/identity_lanes/nn_3d_infer.py)
                        "ops-flip",
                        # nn-3d-infer end
                        # scvi-2 begin: the count samplers and SCVI (tools/identity_lanes/scvi.py)
                        "ops-count-samplers", "neural-scvi",
                        # scvi-2 end
                        # lane verify-new-api (c1be72b881; declared here by lane tfix3-c): SCVI's digest_ and
                        # training_digest_ (tools/identity_lanes/new_api_neural.py); RECORD OWED
                        "scvi-digest",
                        # gnn-edge-1 begin: nn_conv, dmpnn, mesh_block (tools/identity_lanes/gnn_edge.py)
                        "ops-gnn-nn-conv",
                        "ops-gnn-dmpnn",
                        "ops-gnn-mesh-block",
                        # gnn-edge-1 end
                        # onnx-ops-4 begin (tools/identity_lanes/scatter_nd_nms.py)
                        "ops-scatter-nd-nms",
                        # onnx-ops-4 end
                        # onnx-ops-5 begin (tools/identity_lanes/onnx_ops_5.py)
                        "ops-scatter-nd-grad",
                        # onnx-ops-5 end
                        # fft-2 begin: the spectral family and AFNO2D (tools/identity_lanes/spectral_ops.py)
                        "ops-spectral",
                        # fft-2 end
                        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=("LSTMRegressor", "LSTMClassifier", "GRURegressor", "GRUClassifier", "RMSprop", "Adagrad", "AutoARIMA", "STL", "VAR", "MLPClassifier",
                 "MLPRegressor", "RNNRegressor", "RNNClassifier", "Lion", "Adafactor", "LAMB", "Adamax", "NAdam", "StepLR",
                 "ExponentialLR", "OneCycleLR", "LayerNorm", "Theta",
                 "OptimizedTheta", "DynamicTheta", "DynamicOptimizedTheta", "AutoTheta",
                 "CrostonClassic", "CrostonOptimized", "CrostonSBA", "ETS", "DampedETS", "GARCH",
                 "ProphetForecaster", "MoEBlock", "Sequential"),
        display="the sequence lane's recurrent networks and optimizers",
        host_modules=("sequence/ops.mojo", "sequence/exec.mojo", "sequence/recurrent.mojo",
                      "bindings/sequence_pyapi_door.mojo", "sequence/stl.mojo", "sequence/dispatch.mojo", "sequence/vecar.mojo", "sequence/mlp.mojo",
                      "sequence/mlp_fit.mojo", "sequence/adafactor.mojo",
                      "sequence/layernorm.mojo", "sequence/nm.mojo", "sequence/theta.mojo",
                      "sequence/croston.mojo", "sequence/ets.mojo",
                      "sequence/garch.mojo", "sequence/prophet.mojo",
                      "sequence/moe.mojo", "autograd/model.mojo", "autograd/model_ops.mojo",
                      "bindings/autograd_pyapi_door.mojo", "autograd/ops_api.mojo", "autograd/losses.mojo",
                      "autograd/metrics.mojo", "autograd/data.mojo",
                      "autograd/profile.mojo", "autograd/optim.mojo", "autograd/higher.mojo",
                      "autograd/model_checkpoint.mojo", "training/checkpoint.mojo",
                      "autograd/program.mojo", "autograd/weight_import.mojo",
                      # the backward bodies moved out of sequence/recurrent*.mojo and sequence/mlp.mojo
                      "autograd/kernels/recurrent.mojo", "autograd/kernels/recurrent_scan.mojo",
                      "autograd/kernels/mlp.mojo"),
        exports=(
            "x_sequence_host_numeric_mode", "x_sequence_host_vendor", "x_sequence_host_column",
            "x_sequence_host_sabotage", "x_sequence_numeric_mode", "x_sequence_vendor",
            "rnn_fit", "rnn_predict", "optimizer_step", "mlp_fit", "mlp_predict", "layer_norm", "moe_forward",
            # theta, croston, ets, garch, prophet_*, var_fit, var_forecast and stl left the Python surface
            # (lane calltable-xseq, 2026-11-11): the sequence owner reaches them
            # through the native table (core/xseq_entry_table.mojo).
            # the model-description trainer (autograd/model.mojo)
            "model_native_api_v1", "model_fit", "model_predict", "model_n_params", "model_labels", "model_gather_labels",
            "model_fit_labels", "model_predict_labels",
            "moe_backward",
            # the operation session (autograd/ops_api.mojo; mojolearn.ops)
            "ops_session_create", "session_public_api_v1", "ops_session_public_connect",
            "ops_shape",
            # checkpoints (autograd/model_checkpoint.mojo)
            "model_save_checkpoint", "model_checkpoint_info", "model_load_checkpoint",
            "ops_program_fit_native", "ops_session_call", "ops_session_initialize", "ops_program_public_call", "ops_program_execute",
            "ops_program_inspect", "ops_program_control",
            "owned_program_public_api_v1", "ops_owned_program_connect", "ops_owned_program_call",
            "ops_distributed_open", "ops_distributed_load", "ops_distributed_fit",
            "ops_distributed_run", "ops_distributed_state", "ops_distributed_residency",
            "ops_distributed_save", "ops_distributed_close", "ops_distributed_enter", "ops_distributed_exit",
            "ops_partitioned_open", "ops_partitioned_load", "ops_partitioned_fit",
            "ops_partitioned_run", "ops_partitioned_state", "ops_partitioned_residency",
            "ops_partitioned_save", "ops_partitioned_close", "ops_partitioned_enter", "ops_partitioned_exit", "ops_partitioned_profile",
            # weight import (autograd/weight_import.mojo; Sequential.load_state_dict, Session.load_weights)
            "model_import_params",
            # the ONNX model reader (autograd/import_reader.mojo, import_resolve.mojo; importers.onnx.read)
            "onnx_read", "onnx_buffers",
            # the lowering onto session operations (autograd/import_lower.mojo; importers.import_model)
            "onnx_import", "onnx_import_file", "ops_imported_run", "ops_import_model", "ops_torch_program_run",
            # model verification reports (autograd/model_verify.mojo; python -m mojolearn verify-model)
            "verify_digest", "verify_file_sha256", "verify_model_info", "verify_fill", "verify_ring_graph",
            # manifest sync (lane ne1-k-fail-b, 2026-11-07): registered in the binding source
            "onnx_native_api_v1", "ops_graph_record",
            # lane x2-small-mlp-on-executor (2026-11-09): the trainer's captured program
            "small_mlp_program",
        ),
        gate="tools/algos_lane_check.sh (pass 1: CPU == GPU bitwise)",
        wheel_note=(
            "Ships: the recurrent fits and predictions and the optimizer step, the GPU "
            "binding's element bodies looped on the host."
        ),
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {"sequence-lstm": "LSTMRegressor / LSTMClassifier",
                       "sequence-gru": "GRURegressor / GRUClassifier",
                       "sequence-rmsprop": "RMSprop",
                       "sequence-adagrad": "Adagrad",
                       "sequence-autoarima": "AutoARIMA",
                       "sequence-stl": "STL",
                       "sequence-var": "VAR",
                       "sequence-mlp-classifier-partial": "MLPClassifier.partial_fit, Adam continuation",
                       "sequence-mlp-regressor-partial": "MLPRegressor.partial_fit, SGD continuation",
                       "sequence-mlp": "MLPClassifier / MLPRegressor",
                       "sequence-rnn": "RNNRegressor / RNNClassifier",
                       "sequence-lion": "Lion",
                       "sequence-adafactor": "Adafactor",
                       "sequence-adafactor-maximize": "Adafactor ascent on vectors and matrices",
                       "sequence-lamb": "LAMB",
                       "sequence-adamax": "Adamax",
                       "sequence-nadam": "NAdam",
                       "sequence-lr-schedulers": "StepLR / ExponentialLR / OneCycleLR",
                       "sequence-layernorm": "LayerNorm",
                       "sequence-theta": "Theta / AutoTheta",
                       "sequence-croston": "CrostonClassic / CrostonOptimized / CrostonSBA",
                       "sequence-ets": "ETS / DampedETS",
                       "sequence-garch": "GARCH",
                       "sequence-prophet": "ProphetForecaster",
                       "sequence-moe": "MoEBlock",
                       "sequence-tape-sequential": "Sequential forward, backward and optimizer step",
                       "sequence-tape-program": "ops.Session backward and step, and Program.fit",
                       "sequence-blocks-cnn1d": "Sequential 1-D CNN (conv1d, max_pool1d, adaptive_avg_pool1d)",
                       "sequence-blocks-resnet1d": "Sequential ResNet-1D with batch_norm1d and residual_block",
                       "sequence-blocks-inceptiontime": "Sequential InceptionTime module (parallel, batch_norm1d)",
                       "sequence-blocks-gru-lengths": "Sequential gru with sequence lengths",
                       "sequence-blocks-lstm-lengths": "Sequential lstm with sequence lengths",
                       "sequence-composed-transformer": "Sequential composed: rms_norm, attention",
                       "sequence-composed-mamba1": "Sequential composed: selective_scan",
                       "sequence-composed-mamba2": "Sequential composed: ssd_scan",
                       "sequence-composed-mamba3": "Sequential composed: trapezoid_scan",
                       "sequence-composed-recurrent": "Sequential composed: lstm, gru",
                       "sequence-composed-conv1d": "Sequential composed: conv1d, narrow",
                       "sequence-composed-losses": "Sequential losses: l1, smooth_l1, nll, kl_div, bce pos_weight",
                       "sequence-composed-losses-3": "Sequential losses: bce, poisson_nll, soft_margin, hinge_embedding, multilabel_soft_margin",
                       "sequence-composed-losses-4": "Sequential losses: cross_entropy and nll with ignore_index, multi_margin",
                       "sequence-composed-log-softmax-ctc": "Sequential log_softmax (nll, kl_div) and ctc",  # nn-losses-2
                       # nn-recurrent begin
                       "sequence-blocks-bigru-lengths": "Sequential gru, two bidirectional layers, lengths",
                       "sequence-projected-lstm": "Session projected LSTM: forward, backward, state and saved Program",
                       "sequence-blocks-projected-lstm": "Sequential projected LSTM: one training step",
                       "sequence-blocks-bilstm": "Sequential lstm, bidirectional",
                       # nn-recurrent end
                       # lane rnn-parity-D (2026-11-25)
                       "sequence-rnn-weighted-steps": "GRUClassifier: output='sequence', lengths, per-step sample_weight, class_weight, clip_grad_norm",
                       "sequence-rnn-bidi-options": "LSTMRegressor: bidirectional, dropout, bias=False, validation, partial_fit, h_0 / c_0, step refused",
                       "sequence-rnn-step-widths": "LSTMRegressor: step one step at a time equals predict, 8 / 64 / 65 / 300 inputs",
                       "sequence-rnn-padding-labels": "GRUClassifier: output='sequence', a bad length refused before the balanced weights, padding labels are no class",
                       "sequence-rnn-partial-step": "GRU / LSTM / RNN estimators: partial_fit after fit; step in two pieces equals the every-step answer",  # lane w3i11-endpoints
                       # nn-attention begin
                       "sequence-attention-encoder": "Sequential transformer_encoder_layer, positional_encoding",
                       "sequence-attention-cross": "Sequential transformer_decoder_layer, multihead_attention",
                       # nn-attention end
                       # nn-conv begin
                       "sequence-nnconv-transpose": "Sequential conv_transpose1d and conv_transpose2d",
                       "sequence-nnconv-pools": "Sequential adaptive pools and global_max_pool",
                       "sequence-nnconv-pads": "Sequential zero, constant, reflection and replication pads",
                       "sequence-nnconv-upsample": "Sequential upsample (nearest, linear, bilinear)",
                       "sequence-nnconv-shuffle": "Sequential pixel_shuffle and pixel_unshuffle",
                       # nn-conv end
                       # nn-activations begin
                       "sequence-composed-activations": "Sequential composed: the activation and identity layers",
                       "sequence-composed-activations-2": "Sequential composed: relu6, hardtanh, selu, celu, softsign, tanhshrink, logsigmoid, the shrinks, threshold, softmin, glu",
                       "sequence-composed-state": "Sequential params_, optimizer_m_ / _v_ / _w_, digest_, training_digest_, a pickled copy, next_tokens",  # cov-neural
                       "sequence-composed-cov-act": "Sequential composed: relu, sigmoid, tanh and softmax as tape layers (an identity layer before each keeps them unfused)",  # cov-neural
                       "sequence-composed-pads2d-grad": "Sequential composed: the 2-D pads after a conv2d, so their gradients run",  # cov-neural
                       "sequence-composed-train-step": "Sequential.train_step, loss_and_grads, apply_gradients, forward (mse)",
                       "sequence-composed-train-step-ce": "Sequential.train_step, loss_and_grads, apply_gradients, forward (cross_entropy)",
                       "sequence-composed-train-steps": "Sequential.train_steps and the training session: train_step, evaluate, state_dict, fit(resume=True) after steps",  # p090n-resident
                       "sequence-composed-blocks": "Sequential composed: embedding, mamba3_block, transformer_block, rms_norm, tied lm_head",
                       "sequence-composed-mamba1-block": "Sequential composed: mamba1_block",
                       "sequence-composed-mamba2-block": "Sequential composed: mamba2_block",
                       "sequence-composed-moe": "Sequential composed: moe",
                       # nf-leftovers-2: the graph and spectral convolutions as layers (declared in training_lanes,
                       # named here by lane tooling-tests-e: covered_lanes refused the family's lanes and the names
                       # disagreeing)
                       "sequence-composed-graph": "Sequential composed: gcn_conv, sage_conv, gat_conv, gin_conv",
                       "sequence-composed-spectral": "Sequential composed: spectral_conv1d",
                       "sequence-language-model": "LanguageModel (registry parameters), train_step, evaluate, next_tokens",
                       # nn-activations end
                       # nn-norms begin
                       "sequence-norms-resnet1d-gn": "Sequential ResNet-1D with group_norm",
                       "sequence-norms-instance": "Sequential 1-D CNN with instance_norm1d",
                       # nn-norms end
                       # nn-conv3d begin
                       "sequence-composed-conv3d": "Sequential composed: conv3d, max_pool3d, adaptive_avg_pool3d",
                       "sequence-composed-pool3d": "Sequential composed: grouped conv3d, avg_pool3d, max_pool3d",
                       # nn-conv3d end
                       "sequence-composed-unet": "UNet under the dice and dice_ce losses",  # nn-unet-2
                       # fp16-infer-1 begin
                       "sequence-autocast-unet": "UNet predict(dtype=float16): conv2d, the norms, transposed and bilinear upsampling",
                       "sequence-autocast-dense": "Sequential predict(dtype=float16): linear, the activations, layer_norm, residual",
                       "sequence-autocast-conv1d": "Sequential predict(dtype=float16): conv1d on the float32 input, avg_pool1d",
                       "sequence-autocast-conv3d": "Sequential predict(dtype=float16): conv3d and the 3-D pools",
                       "sequence-autocast-sliding-window": "sliding_window_inference(dtype=float16), 2-D and 3-D, flip",  # fp16-infer-2
                       "sequence-resident-weights": "Sequential predict, float32 and float16: the kept weights, a resumed fit, a new params_",  # fp16-storage-1
                       # fp16-infer-1 end
                       # nn-layers-3d begin
                       "sequence-composed-conv-transpose3d": "Sequential composed: ConvTranspose3d, conv_transpose3d",
                       "sequence-composed-upsample3d": "Sequential composed: Upsample on volumes, nearest and trilinear",
                       "sequence-composed-layer-objects": "Sequential composed: Conv3d, ConvTranspose2d, batch_norm3d, instance_norm3d",
                       "sequence-composed-unet3d": "the 3-D UNet under dice_ce",
                       # nn-layers-3d end
                       # nn-3d-infer begin
                       "sequence-composed-3d-flip": "Sequential composed: conv3d, batch_norm3d, flip, instance_norm3d",
                       "sequence-composed-afno2d": "Sequential composed: afno2d and the AFNO2D layer object",  # fft-3
                       "sequence-sliding-window": "Sequential.sliding_window_inference, 2-D and 3-D, mirror augmentation",
                       # nn-3d-infer end
                       "sequence-moe-backward": "MoEBlock backward",
                       "sequence-export-roundtrip": "Sequential export, load and predict",
                       "sequence-onnx-import": "import_model on an ONNX file",
                       "sequence-onnx-import-ops": "import_model on ONNX files of the onnx-ops-4 operators",  # untangle-1
                       "sequence-onnx-import-readers": "import_model: NonMaxSuppression's readers and the onnx-ops-5 value operators",  # untangle-1
                       "sequence-program-save-load": "ops.Program save and Session.load_program",
                       "sequence-device-tensor": "resident sequence tensors through an optimizer",
                       "sequence-adafactor-device": "Adafactor resident parameters, gradients and state",
                       "sequence-lamb-device": "LAMB resident parameters, gradients and state",
                       "sequence-optimizer-state": "NAdam and RMSprop state_dict and load_state_dict",
                       "sequence-layernorm-backward": "layer_norm_backward",
                       "public-theta-variants": "DynamicTheta / OptimizedTheta",
                       # lane nn-optim begin
                       "sequence-optim-rmsprop": "Sequential rmsprop with cosine_warm_restarts and multi_step",
                       "sequence-optim-adagrad": "Sequential adagrad with reduce_on_plateau and cosine",
                       "sequence-optim-adafactor": "Sequential Adafactor matrix and vector updates, groups and checkpoint resume",
                       "sequence-optim-lamb": "Sequential lamb with one_cycle and linear_warmup",
                       "sequence-optim-nadam-radam": "Sequential nadam with linear, radam with warmup_cosine and max_grad_norm",
                       "sequence-optim-adamax-adadelta": "Sequential adamax, adadelta with cyclic, gradient accumulation and clipping",
                       # lane nn-optim end
    # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table (RECORD OWED)
    "check-generic-sequence": "estimator.check across devices for every public sequence and neural class",
    "fn-layer-norm-backward": "layer_norm_backward on host and device-resident inputs",
    "fn-layer-norm-forward": "layer_norm_forward on host and device-resident inputs",
    "generic-attrs-sequence": "the fitted attributes and properties of every public sequence and neural class",
    "generic-digest-sequence": "digest_ and training_digest_ of every public sequence and neural class",
    "generic-params-sequence": "get_params, set_params and clone round trips of every public sequence and neural class",
    "generic-pickle-sequence": "pickle, deepcopy and clone-refit round trips of every public sequence and neural class",
    "m-autoarima-predict": "AutoARIMA: predict",
    "m-prophet-add-seasonality": "ProphetForecaster: seasonality",
    "nn-ep-layernorm": "LayerNorm: layernorm",
    "nn-ep-moe": "MoEBlock: moe",
    "nn-ep-rnn-state": "GRUClassifier, LSTMClassifier, RNNClassifier: state",
    "nn-ep-sequential-conv": "Sequential convolution layers: forward, export and reload",
    "nn-ep-sequential-dense": "Sequential dense layers: forward, export and reload",
    "nn-ep-sequential-lm": "Sequential: lm",
    "nn-pg-imported-program": "Session: program",
    "nn-pg-program-decode": "Session: decode",
    "nn-pg-session-blocks": "Mamba1Block, Session: blocks",
    "ops-per-step-weighted-embedding": "Session: per-step weighted GRU with an embedding, h_0, reverse, streaming",
    "ops-loss-fold-num-den": "Session: weighted loss accumulated as numerator and denominator",
    "nn-tr-schedules": "StepLR, ExponentialLR, OneCycleLR: schedules",
    "nn-tr-seqopt-state": "Adagrad, Adamax, LAMB: state",
    # nn-blocks-scan begin
    "ops-scan-cell": "Session: scan over a captured cell (GRU cell, linear recurrence, reverse, lengths, captured)",
    # nn-blocks-scan end
    "public-theta-variants-forecast": "DynamicTheta, OptimizedTheta: forecast",
    "sequence-croston-forecast": "CrostonClassic, CrostonOptimized, CrostonSBA: forecast",
    "sequence-ets-forecast": "DampedETS, ETS: forecast",
    "sequence-theta-forecast": "AutoTheta, DynamicOptimizedTheta, Theta: forecast",
    # nn-blocks-pg begin
    "ops-param-groups": "Session: optimizer parameter groups, global clip, state dict",
    "ops-param-groups-program-fit": "Program.fit with an optimizer that has parameter groups",
    "training-param-groups": "SGD, AdamW: parameter groups, one clip over every group, state dict",
    # nn-blocks-pg end
    # nn-blocks-pgseq begin
    "sequential-param-groups": "Sequential: compile param_groups and no_decay, checkpoint resume",
    # nn-blocks-pgseq end
    # nn-blocks-scatter begin
    "ops-scatter-segment": "Session: scatter_add, segment_sum, segment_mean, segment_max",
    # nn-blocks-scatter end
    "ops-attention-qkv": "Session: attention over explicit q, k, v (mask, causal, scale, grouped heads)",
    "nn-cbw-custom-vjp": "Session: custom_op / custom with a user-defined backward rule",
    "nn-gradcheck": "ops.gradcheck: a custom_op backward rule against central differences or an expected rule",
    "ops-batch-source-resume": "Program.fit(source=): streamed shard batches, a mid-epoch save_training, a fresh-process load_training",
    # session-ops-verify begin
    "ops-composed-cases": "Session, Program: composed models from data cases (tape, replay, accumulation, groups, scan, tagger, checkpoint)",
    # session-ops-verify end
    # session-ops-resize begin
    "ops-resize": "Session: interpolate, pixel_shuffle, pixel_unshuffle, pad reflect / replicate",
    # session-ops-resize end
    # session-ops-conv begin
    "ops-conv-layers": "Session: conv1d, conv2d (dilation, per-axis), conv3d, conv_transpose1d, conv_transpose2d, conv_transpose3d",
    # session-ops-conv end
    # session-ops-pool begin
    "ops-pool-window": "Session: max / avg pool 1-D, 2-D with options, 3-D, adaptive_avg_pool3d",
    "ops-pool-adaptive": "Session: adaptive avg / max pool 1-D and 2-D, in a scan cell",
    # session-ops-pool end
    # session-ops-rest begin
    "ops-layer-norms": "Session: batch_norm, group_norm, instance_norm (running statistics), Program",
    "ops-select-reduce": "Session: topk, gather, logsumexp, sequence_mask, checkpoint (recompute equals plain)",  # lane w3i11-endpoints
    "ops-special-count": "Session: lgamma, digamma, randn_like, nb / zinb / poisson log-likelihoods, Program.fit",  # lane scvi-1
    "ops-flip": "Session: flip of a permuted view and its gradient",  # nn-3d-infer
    "ops-count-samplers": "Session: gamma_sample, poisson_sample",  # lane scvi-2
    "neural-scvi": "SCVI: fit (KL warm-up, validation, early stopping), latent, normalized expression, predictive sample, ELBO",  # lane scvi-2
    "scvi-digest": "SCVI: digest_ and training_digest_, stable across reads and kept by set_state(get_state())",  # lane verify-new-api
    "ops-gnn-nn-conv": "Session: nn_conv (NNConv), aggr add / mean / max, Program",  # lane gnn-edge-1
    "ops-gnn-dmpnn": "Session: dmpnn (chemprop D-MPNN), bond and atom messages, readouts, head, Program.fit",  # lane gnn-edge-1
    "ops-gnn-mesh-block": "Session: mesh_block (GraphCast encoder-processor-decoder)",  # lane gnn-edge-1
    "ops-scatter-nd-nms": "Session: scatter_nd (none, add, mul, min, max), non_max_suppression and its count",  # onnx-ops-4
    "ops-scatter-nd-grad": "Session: scatter_nd gradients (none, add) through backward",  # onnx-ops-5
    "ops-spectral": "Session: fft, ifft, rfft, irfft (n-d), afno2d, forward and gradients, Program.fit",  # lane fft-2
    "ops-public-tensor-math": "Session tensor arithmetic, gradients, optimizer state and weight loading",
    "ops-public-control-graph": "Program and ImportedProgram conditionals, loops and checkpointed owners",
    "ops-layer-activations": "Session: prelu, mish",
    "ops-layer-attention": "Session: multi_head_attention (self causal, cross with key_lengths), positional_encoding, Program",
    "ops-layer-losses": "Session: smooth_l1_loss, nll_loss, kl_div, binary_cross_entropy_with_logits(pos_weight)",
    "ops-layer-ctc": "Session: ctc_loss (ids and float targets, mean and sum), Program",
    "ops-layer-ssm": "Session: selective_scan, ssd_scan, trapezoid_scan",
    # session-ops-rest end
                       }
PUBLIC_PENDING_LANES = {
    "sequence-adafactor-maximize": "no reference",
    # lane w3f2-main (2026-11-24): "no reference", not "unwatched": the shipped table
    # (verify_reference/table.json) carries no cell for these lanes, so every part reads OWED
    # (gating, never a pass) until the release record admits them (test_host_surface).
    "sequence-tape-sequential": "unwatched",
    "sequence-tape-program": "unwatched",
    "sequence-blocks-cnn1d": "no reference",
    "sequence-blocks-resnet1d": "no reference",
    "sequence-blocks-inceptiontime": "no reference",
    "sequence-blocks-gru-lengths": "no reference",
    "sequence-blocks-lstm-lengths": "no reference",
    "sequence-composed-transformer": "no reference",
    "sequence-composed-mamba1": "no reference",
    "sequence-composed-mamba2": "no reference",
    "sequence-composed-mamba3": "no reference",
    "sequence-composed-recurrent": "no reference",
    "sequence-composed-conv1d": "no reference",
    "sequence-composed-losses": "no reference",  # lane nn-losses
    "sequence-composed-losses-3": "no reference",  # lane p090n-optim
    "sequence-composed-losses-4": "no reference",  # lane p090n-loss2
    "sequence-composed-log-softmax-ctc": "no reference",  # lane nn-losses-2
    # nn-recurrent begin
    "sequence-blocks-bigru-lengths": "no reference",
    "sequence-blocks-bilstm": "no reference",
    "sequence-projected-lstm": "no reference",
    "sequence-blocks-projected-lstm": "no reference",
    # nn-recurrent end
    "sequence-mlp-classifier-partial": "no reference",
    "sequence-mlp-regressor-partial": "no reference",
    "sequence-rnn-weighted-steps": "no reference",  # lane rnn-parity-D
    "sequence-rnn-bidi-options": "no reference",  # lane rnn-parity-D
    "sequence-rnn-step-widths": "no reference",  # lane rnn-step-bits
    "sequence-rnn-padding-labels": "no reference",  # lane rnn-review-fixes
    "sequence-rnn-partial-step": "no reference",  # lane w3i11-endpoints
    # nn-attention begin
    "sequence-attention-encoder": "no reference",
    "sequence-attention-cross": "no reference",
    # nn-attention end
    # nn-conv begin
    "sequence-nnconv-transpose": "no reference",
    "sequence-nnconv-pools": "no reference",
    "sequence-nnconv-pads": "no reference",
    "sequence-nnconv-upsample": "no reference",
    "sequence-nnconv-shuffle": "no reference",
    # nn-conv end
    # nn-activations begin
    "sequence-composed-activations": "no reference",
    "sequence-composed-activations-2": "no reference",
    "sequence-composed-state": "no reference",  # cov-neural
    "sequence-composed-cov-act": "no reference",  # cov-neural
    "sequence-composed-pads2d-grad": "no reference",  # cov-neural
    "sequence-composed-train-step": "no reference",
    "sequence-composed-train-step-ce": "no reference",
    "sequence-composed-train-steps": "no reference",  # p090n-resident
    "sequence-composed-blocks": "no reference",
    "sequence-composed-mamba1-block": "no reference",
    "sequence-composed-mamba2-block": "no reference",
    "sequence-composed-moe": "no reference",
    "sequence-composed-graph": "no reference",  # nf-leftovers-2
    "sequence-composed-spectral": "no reference",  # nf-leftovers-2
    "sequence-language-model": "no reference",
    # nn-activations end
    # nn-norms begin
    "sequence-norms-resnet1d-gn": "no reference",
    "sequence-norms-instance": "no reference",
    # nn-norms end
    # nn-conv3d begin
    "sequence-composed-conv3d": "no reference",
    "sequence-composed-pool3d": "no reference",
    # nn-conv3d end
    "sequence-composed-unet": "no reference",  # nn-unet-2
    # fp16-infer-1 begin
    "sequence-autocast-unet": "no reference", "sequence-autocast-dense": "no reference",
    "sequence-autocast-conv1d": "no reference", "sequence-autocast-conv3d": "no reference",
    "sequence-autocast-sliding-window": "no reference",  # fp16-infer-2
    "sequence-resident-weights": "no reference",  # fp16-storage-1
    # fp16-infer-1 end
    # nn-layers-3d begin
    "sequence-composed-conv-transpose3d": "no reference",
    "sequence-composed-upsample3d": "no reference",
    "sequence-composed-layer-objects": "no reference",
    "sequence-composed-unet3d": "no reference",
    # nn-layers-3d end
    "sequence-composed-3d-flip": "no reference",  # nn-3d-infer
    "sequence-composed-afno2d": "no reference",  # fft-3
    "sequence-sliding-window": "no reference",  # nn-3d-infer
    "sequence-moe-backward": "unwatched",
    "sequence-export-roundtrip": "unwatched",
    "sequence-onnx-import": "unwatched",
    "sequence-onnx-import-ops": "no reference",  # untangle-1; RECORD OWED
    "sequence-onnx-import-readers": "no reference",  # untangle-1; RECORD OWED
    "sequence-program-save-load": "unwatched",
    "sequence-device-tensor": "unwatched",
    "sequence-adafactor-device": "unwatched",
    "sequence-lamb-device": "unwatched",
    "sequence-optimizer-state": "unwatched",
    "sequence-layernorm-backward": "unwatched",
    "public-theta-variants": "unwatched",
    # lane nn-optim begin
    "sequence-optim-rmsprop": "no reference",
    "sequence-optim-adagrad": "no reference",
    "sequence-optim-lamb": "no reference",
    "sequence-optim-adafactor": "no reference",
    "sequence-optim-nadam-radam": "no reference",  # lane p090n-optim
    "sequence-optim-adamax-adadelta": "no reference",
    # lane nn-optim end
    # nn-blocks-scatter begin
    "ops-scatter-segment": "no reference",
    # nn-blocks-scatter end
    "ops-attention-qkv": "no reference",  # nn-blocks-qkv (w3-integrate-10: declared)
    "nn-cbw-custom-vjp": "no reference",  # nn-blocks-cbw (w3-integrate-10: declared)
    "nn-gradcheck": "no reference",  # p090n-gradcheck (new lane: recorded at the release)
    # session-ops-resize begin
    "ops-resize": "no reference",
    # session-ops-resize end
    # session-ops-conv begin
    "ops-conv-layers": "no reference",
    # session-ops-conv end
    # session-ops-pool begin
    "ops-pool-window": "no reference",
    "ops-pool-adaptive": "no reference",
    # session-ops-pool end
    # session-ops-rest begin
    "ops-layer-norms": "no reference",
    "ops-select-reduce": "no reference",  # lane w3i11-endpoints
    "ops-special-count": "no reference",  # lane scvi-1
    "ops-flip": "no reference",  # nn-3d-infer
    "ops-count-samplers": "no reference",  # lane scvi-2
    "neural-scvi": "no reference",  # lane scvi-2
    "scvi-digest": "no reference",  # lane verify-new-api
    "ops-gnn-nn-conv": "no reference",  # lane gnn-edge-1
    "ops-gnn-dmpnn": "no reference",  # lane gnn-edge-1
    "ops-gnn-mesh-block": "no reference",  # lane gnn-edge-1
    "ops-scatter-nd-nms": "no reference",  # onnx-ops-4
    "ops-scatter-nd-grad": "no reference",  # onnx-ops-5
    "ops-spectral": "no reference",  # lane fft-2
    "ops-public-tensor-math": "no reference",
    "ops-public-control-graph": "no reference",
    "ops-layer-activations": "no reference",
    "ops-layer-attention": "no reference",
    "ops-layer-losses": "no reference",
    "ops-layer-ctc": "no reference",
    "ops-layer-ssm": "no reference",
    # session-ops-rest end
}
