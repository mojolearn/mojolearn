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
                  per tensor [offset in params_, rank, dims...] in the model's own (native) layout, state_dict order.
  LIVE_OP_VIEW    once per optimizer step: answer [LIVE_A_PARAMS], [LIVE_A_COUNT], [LIVE_A_KEY] only (nothing is
                  copied; the storage may have moved since the last step: a fit, a load_state_dict).
  LIVE_OP_DONE    after a step wrote the storage: the model's resident weight token renewed (its next predict reads
                  the new weights); no answer.

The layout key changes when the model's description words change (its layers or its input width): a bound optimizer
compares it every step and refuses a model whose parameters are no longer the tensors it was bound to.
"""

#: the model member's query of this protocol; above every schema query of Sequential (0 .. 127)
comptime LIVE_QUERY = 200
#: the operations (word LIVE_W_OP)
comptime LIVE_OP_LAYOUT = 0
comptime LIVE_OP_VIEW = 1
comptime LIVE_OP_DONE = 2
#: the call's float64 words (addresses are below 2^53, exact)
comptime LIVE_W_OP = 0
comptime LIVE_W_ANSWER = 1    # the address of the LIVE_ANSWERS Int64 answer words
comptime LIVE_W_SHAPES = 2    # LIVE_OP_LAYOUT: the Int shape words' address
comptime LIVE_W_CAPACITY = 3  # LIVE_OP_LAYOUT: their capacity
comptime LIVE_WORDS = 4
#: the answer words
comptime LIVE_A_PARAMS = 0
comptime LIVE_A_COUNT = 1
comptime LIVE_A_KEY = 2
comptime LIVE_A_TENSORS = 3
comptime LIVE_ANSWERS = 4
#: a tensor's shape record: [offset, rank] then its rank dims
comptime LIVE_SHAPE_HEAD = 2
