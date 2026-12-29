# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The operation codes of the sequence model table (THE TABLE'S THREE GROUPS below names its entries), moved UNCHANGED out of sequence/neural_model_dispatch.mojo (which imports them
back) by sub-lane split-stack-nn (round 3 untangle, 2026-12-08): a member that calls the table through its route's
EntryRef (training/mlp_member.mojo, sequence/sequence_member.mojo, x_cnn/cnn_member.mojo, sequence/sequential_member.mojo
...) names the operation without compiling the kernels behind it. A LEAF: constants only, no import."""

comptime RNN_FIT = 4
comptime RNN_PREDICT = 5
comptime MLP_FIT = 6
comptime MLP_PREDICT = 7
# 8: unused (it was the class-code cast of a label column; no caller named it. Every fit casts its labels itself, through
# core/label_cast.mojo and sequence/label_cast_device.mojo). The number stays taken and the entry refuses it. Lane w1083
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
# 21: unused (the checkpoint save: sequence/sequential_member.mojo builds the file itself). Lane w1083
# 22: unused (the checkpoint's description: the member reads it itself). Lane w1083
# 23: unused (the checkpoint load: the member's own). Lane w1083
# 24: unused (verify_model's digest: autograd/model_verify.mojo `verify_digest`, called by its users itself). Lane w1083
# 25: unused (verify_model's seeded inputs: `verify_fill`, called by its users itself). Lane w1083
# 26: unused (a file's SHA-256: autograd/model_verify_entry.mojo calls `verify_file_sha256` itself). Lane w1083
# 27: unused (a model file's kind and description hash: `verify_model_info`, called by its users itself). Lane w1083
# 28: unused (a program's parameter count: `model_counts_native`, called by the member itself). Lane w1083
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
# 33: unused (a resident sequence tensor's allocation: sequence/opt_public_device.mojo makes its own). Lane w1083
# 34: unused (a resident sequence tensor's release: sequence/opt_public_device.mojo frees its own). Lane w1083
# 35: unused (a resident sequence tensor's upload). Lane w1083
# 36: unused (a resident sequence tensor's download). Lane w1083
# 37: unused (a device copy between two resident sequence tensors). Lane w1083
# 38: unused (LayerNorm over resident sequence tensors the caller had made). Lane w1083
# 39: unused (the same, making its outputs. A LayerNorm layer runs on a Session's tensors itself,
# sequence/nn_layer_member.mojo). Lane w1083
# 40: unused (the MoE forward over resident sequence tensors the caller had made). Lane w1083
# 41: unused (the same, making its outputs. An MoEBlock runs on a Session's tensors itself,
# sequence/nn_graph_layer_member.mojo). Lane w1083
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
# lane w1047: clip_grad_norm_ by a norm other than the L2, for the training functions' entry: autograd/clip_norm_call.mojo
comptime SEQ_CLIP_NORM = 47
comptime MODEL_OPERATION_COUNT = 48

# THE TABLE'S THREE GROUPS (lane w981 and its audit, 2026-12-28). The table is three C entries, each in a file of its
# own per column (sequence/model_{host,device}_dispatch.mojo `model_native_v1`, fits_{host,device}_dispatch.mojo
# `fits_native_v1`, layer_ops_{host,device}_dispatch.mojo `layer_ops_native_v1`), each serving the operations of one
# group and refusing the others in words, so that a library unit of the split C library holds one group, instantiates
# none of the other two and reads none of their files (capi/split/unit_nnseq.mojo, unit_nnfits.mojo, unit_nnops.mojo).
# A group is the set of operations ONE kind of route calls through its entry
# (autograd/seam_nnrt_entries.mojo: `nnrt_entry_seq_model`, `nnrt_entry_seq_fits`, `nnrt_entry_seq_ops`):
#   MODEL  a Sequential's whole-model engine (sequence/sequential_member.mojo): MODEL_FIT, MODEL_FIT_LABELS,
#          MODEL_PREDICT, MODEL_PREDICT_LABELS (0 .. 3, autograd/model_descriptor.mojo), the model-file operations
#          (21 .. 28), MODEL_IMPORT_PARAMS, MODEL_EXPORT_PARAMS, MODEL_LIVE_STEP
#   FITS   the estimators' fits and their consumed outputs (training/mlp_member.mojo, sequence/sequence_member.mojo,
#          x_cnn/cnn_member.mojo through sequence/xseq_neural_run.mojo): RNN_FIT .. MODEL_UNIFORM (4 .. 12),
#          SESSION_CLOSE (the CNN's resident predict session), CNN_FIT, CNN_PREDICT, CNN_OPEN
#   OPS    the layer operations (sequence/nn_layer_member.mojo, sequence/nn_graph_layer_member.mojo, the training
#          functions' entry training/fn_entry_nn2b.mojo): SEQ_LAYER_NORM .. SEQ_MOE_WEIGHTS_FREE (30 .. 43),
#          SEQ_CROSS_ENTROPY, SEQ_CLIP_NORM
# SESSION_OPEN, PROGRAM_DEVICE_RUN, PROGRAM_IMPORT and PROGRAM_HOST_RUN (13, 15, 16, 17) are in no group: nothing
# calls them since the Python doors went (sequence/model_host_dispatch.mojo says what was removed), and each entry
# refuses them. Their numbers stay taken, so no other operation's number moved.
