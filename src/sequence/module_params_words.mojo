# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF A STANDALONE OPTIMIZER'S CALL OF A SEQUENTIAL (lane w600a, 2026-12-22; task S1 of
docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md): the one protocol by which an optimizer bound to a model
(`SGD(model.parameters())`, the C form `module=` at construction) steps THE MODEL'S OWN parameter storage in place.

A LEAF, imported by both sides and importing nothing: the Sequential's member (sequence/sequential_member.mojo
`_params_live`, the nnlayer unit) answers the call and the optimizer (training/module_live_params.mojo, the nnsession
unit) makes it, so neither unit compiles the other's code (tools/ops/capi_units.json; the call itself goes through the
model state's own member entry, the plan's MemberRef the model was made with: the seam every nested state's reader
uses).

One TRANSFORM call of the model's member with query LIVE_QUERY (no schema row names it) and MEMBER_FIT_OPTIONS
words (LIVE_W_*); every answer is written into the caller's Int64 words at LIVE_W_ANSWER:

  LIVE_OP_LAYOUT  once, at the optimizer's bind: answer [LIVE_A_PARAMS] the address of the model's parameter storage
                  (params_, float32, the order and layouts the compiled fit steps), [LIVE_A_COUNT] its float count,
                  [LIVE_A_KEY] the layout key, [LIVE_A_TENSORS] the tensor count, or -(the words needed) when the
                  shape buffer at LIVE_W_SHAPES (LIVE_W_CAPACITY Int words) is too small; the shape buffer then holds
                  per tensor [offset in params_, rank, layout blocks B, dims..., B x LIVE_BLOCK_WORDS] in the model's own
                  (stored) layout, state_dict order. THE LAYOUT WORD (lane w703a): B 0, PyTorch lays the tensor out as it
                  is stored; else PyTorch's is a matrix of the blocks' rows, each block [its first PyTorch row, its rows
                  R, its first word from the tensor's], the transpose of a stored (in, R) matrix (a linear layer's
                  weight one block; an attention's in_proj_weight one or two). Known from the layer's kind
                  (autograd/weight_import.mojo), never from the shape: a square weight says so like any other.
  LIVE_OP_VIEW    once per optimizer step: answer [LIVE_A_PARAMS], [LIVE_A_COUNT], [LIVE_A_KEY] only (nothing is
                  copied; the storage may have moved since the last step: a fit, a load_state_dict).
  LIVE_OP_DONE    after a step wrote the storage: the model's resident weight token renewed (its next predict reads
                  the new weights); no answer.

The layout key changes when the model's description words change (its layers or its input width): a bound optimizer
compares it every step and refuses a model whose parameters are no longer the tensors it was bound to.

THE STEP IN THE MODEL'S OWN LIBRARY (lane w605, 2026-12-22). VIEW / DONE hand the optimizer the model's HOST storage;
on a GPU library that storage is the stale side of the model's training session (sequence/
model_train_session_device.mojo) and every step paid an upload and a download of the whole model. Since w605 the
bound optimizer's update runs where the model's storage lives, on every column: the optimizer sends the model a STEP
request and the model's library (its model entry's MODEL_LIVE_STEP, sequence/model_live_device.mojo on a GPU column,
sequence/model_live_host.mojo on the CPU column; the one body sequence/model_live_step.mojo) runs the compiled fit's
own update kernels (op_opt, lamb_core, adafactor_update, the fit's clip and the GradScaler's unscale) on the session's
device buffers in place, with the optimizer's state kept in ONE BLOCK per optimizer in that library (allocated once,
at the optimizer's first step there; persistent across steps; freed by RELEASE when the optimizer goes). The words
of these calls are LIVE_W_REQUEST .. LIVE_W_FLOATS_COUNT (an Int64 request and its Float64 scalars, laid out by the
LS_* words below); the answers are LIVE_A_OWNER .. LIVE_A_COEF.

  LIVE_OP_OPEN    the model's storage made ready for steps (a GPU column: its training session opened, the parameters
                  uploaded ONCE; the CPU column: nothing); answer [LIVE_A_OWNER] the model's session owner word,
                  [LIVE_A_TOKEN] its session token, [LIVE_A_PARAMS] / [LIVE_A_COUNT] / [LIVE_A_KEY] as VIEW.
  LIVE_OP_STEP    one request of LS_PHASE (the step, a device unscale, a gradient's upload or download, the block's
                  state read or written, the block released) over the models the request names (the first is the
                  called model, the others opened by OPEN in the same optimizer call).
  LIVE_OP_SETTLE  params_to_host(): the model's session settled (its parameters into params_).
"""

#: the model member's query of this protocol; above every schema query of Sequential (0 .. 127)
comptime LIVE_QUERY = 200
#: the operations (word LIVE_W_OP)
comptime LIVE_OP_LAYOUT = 0
comptime LIVE_OP_VIEW = 1
comptime LIVE_OP_DONE = 2
# lane w605: the step in the model's own library (module note)
comptime LIVE_OP_OPEN = 3
comptime LIVE_OP_STEP = 4
comptime LIVE_OP_SETTLE = 5
#: the call's float64 words (addresses are below 2^53, exact)
comptime LIVE_W_OP = 0
comptime LIVE_W_ANSWER = 1    # the address of the LIVE_ANSWERS Int64 answer words
comptime LIVE_W_SHAPES = 2    # LIVE_OP_LAYOUT: the Int shape words' address
comptime LIVE_W_CAPACITY = 3  # LIVE_OP_LAYOUT: their capacity
comptime LIVE_W_REQUEST = 4   # LIVE_OP_STEP: the Int64 request words' address (LS_*)
comptime LIVE_W_REQUEST_COUNT = 5
comptime LIVE_W_FLOATS = 6    # LIVE_OP_STEP: the Float64 scalar words' address (LF_*)
comptime LIVE_W_FLOATS_COUNT = 7
#: the words of LAYOUT / VIEW / DONE (the first four); OPEN / STEP / SETTLE send all eight
comptime LIVE_WORDS_VIEW = 4
comptime LIVE_WORDS = 8
#: the answer words
comptime LIVE_A_PARAMS = 0
comptime LIVE_A_COUNT = 1
comptime LIVE_A_KEY = 2
comptime LIVE_A_TENSORS = 3
comptime LIVE_A_OWNER = 4     # OPEN: the model's session owner word (its member slot's address)
comptime LIVE_A_TOKEN = 5     # OPEN: its session token (0 on the CPU column: no session)
comptime LIVE_A_FOUND = 6     # STEP (a device unscale): 1 when a gradient word was not finite
comptime LIVE_A_NORM = 7      # STEP with the clip: the total norm's float32 bits
comptime LIVE_A_COEF = 8      # STEP with the clip: the clip coefficient's float32 bits
comptime LIVE_ANSWERS = 9
#: a tensor's shape record: [offset, rank, layout blocks], its rank dims, then the blocks (THE LAYOUT WORD above)
comptime LIVE_SHAPE_HEAD = 3
comptime LIVE_BLOCK_WORDS = 3  # a layout block: [first PyTorch row, rows, first stored word from the tensor's]

# ---------------------------------------------------------------- lane w605: THE STEP REQUEST (Int64 words)
#: LS_PHASE values
comptime LIVE_PHASE_STEP = 0        # [the device gradient unscaled] [the clip] the update
# (1 was GradScaler.unscale_ of a bound optimizer's device gradient, unreleased: deleted by lane w703b, the scaler unscales
# any optimizer's device gradient itself: sequence/opt_public.mojo seq_grads_unscale_on)
comptime LIVE_PHASE_GRADS_UP = 2    # grads_to_device: the host gradient into the block's kept gradient
comptime LIVE_PHASE_GRADS_DOWN = 3  # grads_to_host: the block's kept gradient into the host gradient
comptime LIVE_PHASE_STATE_GET = 4   # the block's state into the optimizer's host words (LS state entries)
comptime LIVE_PHASE_STATE_PUT = 5   # the optimizer's host words into the block's state (creates the block)
comptime LIVE_PHASE_RELEASE = 6     # the optimizer's block freed
#: LS_FORM values: which of the compiled fit's update bodies
comptime LIVE_FORM_OPT = 0          # one element launch a range (SGD, Adam, AdamW, RMSprop, Adagrad, Lion, Adamax,
                                    # NAdam: op_opt; RAdam, Adadelta: autograd/nn_optim_ops.mojo)
comptime LIVE_FORM_LAMB = 1         # lamb_core over each range's tensors
comptime LIVE_FORM_ADAFACTOR = 2    # adafactor_update per tensor of each range
comptime LIVE_FORM_AMSGRAD = 3      # Adam / AdamW with amsgrad=True (lane w703c; sequence/model_live_amsgrad.mojo, the
                                    # CPU column's training/host/amsgrad_host.mojo): one launch a range, three slots
#: LS_GRAD values: where the step's gradient is
comptime LIVE_GRAD_HOST = 0         # one host float32 vector per model (params_ order)
comptime LIVE_GRAD_DEVICE = 1       # one device array per model (its device address; CUDA / ROCm, this device)
comptime LIVE_GRAD_KEPT = 2         # the block's kept gradient (grads_to_device)
comptime LIVE_GRAD_PACKED = 3       # ONE host float32 vector of the block's N words in packed (registry) order, at
                                    # the first model's LS_M_GRAD (step_all_reduce's reduced gradient)
comptime LIVE_GRAD_PACKED_DEVICE = 4  # the same vector in device memory (replica gradients given as device arrays:
                                    # training/optimizer_device_mean.mojo, lane w703c): read in place, never copied
#: the request's head words
comptime LS_PHASE = 0
comptime LS_KEY = 1         # the optimizer's key (its C state handle): one block per key
comptime LS_FORM = 2
comptime LS_MODELS = 3      # M models (M entries of LS_MODEL_WORDS after the head)
comptime LS_N = 4           # the block's floats: the packed tensors of every model
comptime LS_PACKED = 5      # 0: one model whose tensors tile its storage (stepped in place); 1: packed copies
comptime LS_GRAD = 6        # LIVE_GRAD_*
comptime LS_CLIP = 7        # 1: clip_grad_norm_(max_norm) before the update (LF_MAX_NORM)
comptime LS_SCALED = 8      # 1: unscale the device gradient first (GradScaler.step; LF_INV_SCALE)
comptime LS_WRITE_BACK = 9  # 1: the clipped gradient written back into the caller's gradient storage
comptime LS_RANGES = 10     # R update ranges, LS_RANGE_WORDS each: every form steps them in order
comptime LS_RUNS = 11       # Q packing runs (LS_RUN_WORDS each): a model's contiguous tensors
comptime LS_TENSORS = 12    # T tensors (LS_TENSOR_WORDS each): every STATE_PUT (the block's tables are made from
                            # them: the clip's, LAMB's), and Adafactor's every step (its factors' shapes)
comptime LS_SLOTS = 13      # the state slots the form keeps: bit 0 S1, bit 1 S2, bit 2 S3
comptime LS_STATES = 14     # E state entries (STATE_GET / STATE_PUT; LS_STATE_WORDS each)
comptime LS_HEAD = 15
# (lane w703: the head's one negate, step and LAMB-flags words, 0.9.2 unreleased, moved into each range: a parameter
# group has its own maximize, step count and flags)
#: per model (M of them): its session owner word, its session token, its params_ floats, the address of its storage
#: (the CPU column: params_, stepped in place; a GPU column writes its session buffer's address here), its gradient's
#: address (host or device; 0 for the kept gradient), the layout key it was bound under (the called model refuses a
#: step when its key or its float count changed: its layers or its input width did)
comptime LS_MODEL_WORDS = 6
comptime LS_M_OWNER = 0
comptime LS_M_TOKEN = 1
comptime LS_M_N = 2
comptime LS_M_PARAMS = 3
comptime LS_M_GRAD = 4
comptime LS_M_KEY = 5
#: per packing run: [model, offset in its params_ (floats), offset in the block (floats), floats]
comptime LS_RUN_WORDS = 4
#: per update range (a parameter group, or a run of its tensors): [block offset lo, hi, the kind (op_opt's; RAdam 12 and
#: Adadelta 13 as autograd/nn_optim.mojo NN_OPT_*), flags (op_opt's, or LAMB's: sequence/lamb_core.mojo), the one-based
#: step word, 1 for maximize (the update reads -g: a compile-time variant of the kernel, the gradient never written),
#: the range's first tensor and its tensor count (LAMB, Adafactor)]; its scalars at LF_RANGE + LF_RANGE_WORDS r
comptime LS_RANGE_WORDS = 8
comptime LS_R_LO = 0
comptime LS_R_HI = 1
comptime LS_R_KIND = 2
comptime LS_R_FLAGS = 3
comptime LS_R_STEP = 4
comptime LS_R_NEGATE = 5
comptime LS_R_FIRST = 6
comptime LS_R_COUNT = 7
#: per tensor: [block offset, rows R, cols C (0: a vector)]
comptime LS_TENSOR_WORDS = 3
#: per state entry: [slot 0 .. 2, block offset, floats, host address]
comptime LS_STATE_WORDS = 4

# ---------------------------------------------------------------- lane w605: THE STEP'S SCALARS (Float64 words)
comptime LF_MAX_NORM = 0     # clip_grad_norm_'s max_norm (LS_CLIP)
comptime LF_INV_SCALE = 1    # 1 / the GradScaler's scale, the host's float32 (LS_SCALED)
comptime LF_RANGE = 2        # range r's eight at LF_RANGE + LF_RANGE_WORDS r, by the form:
                             # OPT: lr, f1, f2, eps, weight_decay, f5, f6, f7 (the host scalars of the step, computed
                             # by the optimizer as opt_scalars does; RAdam's f5, f6 torch_radam_scalars);
                             # LAMB: lr, beta1, beta2, eps, weight_decay, max_grad_norm, bc1, bc2;
                             # Adafactor: lr, beta2_decay, eps1, eps2, clip threshold, weight_decay, 0, 0
                             # (the state's first words, Adagrad's initial_accumulator_value included, come with the
                             # block's STATE_PUT from the optimizer's host words: no fill word)
comptime LF_RANGE_WORDS = 8
