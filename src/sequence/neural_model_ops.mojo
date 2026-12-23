# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The operation codes of the sequence model table (`model_native_v1`, sequence/model_host_dispatch.mojo /
sequence/model_device_dispatch.mojo), moved UNCHANGED out of sequence/neural_model_dispatch.mojo (which imports them
back) by sub-lane split-stack-nn (round 3 untangle, 2026-12-08): a member that calls the table through its route's
EntryRef (training/mlp_member.mojo, sequence/sequence_member.mojo, x_cnn/cnn_member.mojo, sequence/sequential_member.mojo
...) names the operation without compiling the kernels behind it. A LEAF: constants only, no import."""

comptime RNN_FIT = 4
comptime RNN_PREDICT = 5
comptime MLP_FIT = 6
comptime MLP_PREDICT = 7
comptime MODEL_LABELS = 8
comptime MODEL_ARGMAX = 9
comptime MODEL_MIN = 10
comptime MODEL_THRESHOLD = 11
comptime MODEL_UNIFORM = 12
comptime SESSION_OPEN = 13
comptime SESSION_CLOSE = 14
comptime PROGRAM_DEVICE_RUN = 15
comptime PROGRAM_IMPORT = 16
comptime PROGRAM_HOST_RUN = 17
# lane x8-cnn-on-executor: CNNClassifier fit and predict on the program
# executor (sequence/cnn_classifier_program.mojo)
comptime CNN_FIT = 18
# lane x8b-cnn-resident-predict: CNN_PREDICT runs on the resident session
# CNN_OPEN made (the fitted parameters uploaded once)
comptime CNN_PREDICT = 19
comptime CNN_OPEN = 20
# lane dw-autograd-seq (2026-11-21): the Sequential model-file operations
# (checkpoint save / info / load, the verify sidecar's four numbers, the
# parameter count and the weight import) are operations of this descriptor,
# served by sequence/model_file_dispatch.mojo in both images. Before, the
# Sequential door reached each through the x_sequence binding's Python entry
# of the same name (a CPython call with Python lists of words inside RUN).
# The same typed functions run (autograd/model_checkpoint.mojo,
# autograd/model_verify.mojo, autograd/weight_import.mojo): no bit changes.
comptime MODEL_SAVE_CHECKPOINT = 21
comptime MODEL_CHECKPOINT_INFO = 22
comptime MODEL_LOAD_CHECKPOINT = 23
comptime MODEL_VERIFY_DIGEST = 24
comptime MODEL_VERIFY_FILL = 25
comptime MODEL_VERIFY_FILE_SHA256 = 26
comptime MODEL_VERIFY_MODEL_INFO = 27
comptime MODEL_N_PARAMS = 28
comptime MODEL_IMPORT_PARAMS = 29
# lane dw-autograd-seq (2026-11-21, continuation): the sequence layer and
# resident-tensor operations (LayerNorm, the sparse MoE block, the resident
# sequence tensors and the MoE resident weights) are operations of this
# descriptor in both images. SEQ_LAYER_NORM, SEQ_MOE_FORWARD and
# SEQ_MOE_BACKWARD run on either executor (sequence/sequence_ops_dispatch.mojo);
# SEQ_TENSOR_ALLOC .. SEQ_MOE_WEIGHTS_FREE need device tensors and are served
# by the device image only (sequence/sequence_ops_device_dispatch.mojo): the
# host image has no host kernel for them and refuses each in words. Before,
# the doors reached each through the binding's Python entry of the same name
# and decided device against host by whether that NAME was present. The same
# typed functions run: no bit changes.
comptime SEQ_LAYER_NORM = 30
comptime SEQ_MOE_FORWARD = 31
comptime SEQ_MOE_BACKWARD = 32
comptime SEQ_TENSOR_ALLOC = 33
comptime SEQ_TENSOR_FREE = 34
comptime SEQ_TENSOR_UPLOAD = 35
comptime SEQ_TENSOR_DOWNLOAD = 36
comptime SEQ_TENSOR_COPY = 37
comptime SEQ_LAYER_NORM_DEV = 38
comptime SEQ_LAYER_NORM_DEV_ALLOC = 39
comptime SEQ_MOE_FORWARD_DEV = 40
comptime SEQ_MOE_FORWARD_DEV_ALLOC = 41
comptime SEQ_MOE_WEIGHTS_PUT = 42
comptime SEQ_MOE_WEIGHTS_FREE = 43
# lane api-torch round 2 (2026-11-21): Sequential.state_dict's weight export
# (autograd/weight_import.mojo model_export_params), on either executor.
comptime MODEL_EXPORT_PARAMS = 44
# lane w601a: the top-level mojolearn.cross_entropy on the Session's one class-code body, answered by this table's
# unit (it holds the tape) for the training functions' entry (training/fn_entry_nn2b.mojo _cross_entropy, its
# sequence-table companion): sequence/sequence_ops_dispatch.mojo, autograd/ce_classes_call.mojo
comptime SEQ_CROSS_ENTROPY = 45
# lane w605: a standalone optimizer's step of a Sequential's own parameters where they live (the model's training
# session on a GPU column, params_ on the CPU column): sequence/model_live_device.mojo, sequence/model_live_host.mojo,
# the one body sequence/model_live_step.mojo; the words sequence/module_params_words.mojo (LIVE_OP_OPEN / STEP)
comptime MODEL_LIVE_STEP = 46
comptime MODEL_OPERATION_COUNT = 47
