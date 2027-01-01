# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sequential's float16 weights, resident on the device (lane fp16-infer-2, 2026-11-29).

`Sequential.predict(X, dtype='float16')` (and predict_proba, the label predict and the float16 sliding window) runs
the fp16 autocast plan of autograd/model.mojo (_HalfForwardTopology): the float16-compute layers read float16
weights. Before this lane every such call uploaded params_ and rounded each of those layers' weights again (one
upload and one launch a layer, every call). Now the binding names the model's float16 block in the predict's
options (MODEL_RESIDENT_MARK: the model's identity word, the block's token, the parameter count;
bindings/sequential_execution_pack.mojo `_sequential_resident_block`), and the device dispatch serves it here: the
first float16 predict of a model uploads params_ once, rounds the float16-compute layers' ranges once
(model_half_params_build, the same body the per-call path runs) and keeps the block in the sequence resident
store (sequence/perf3_seq_resident.mojo); every later float16 predict reads it in place (no allocation, upload or
rounding). The binding mints a new token whenever the parameters change (fit, a replaced params_ or layer list,
load_state_dict, to(), any model field assignment), so a stale block is never read; the store frees it at the
model's death, on a new token, or least recently used.

The block is built before it is kept: its upload and rounding are queued on the shared in-order sequence context
before seq_resident_adopt publishes it, so a predict on another thread that finds it queues behind them.

THE FLOAT32 BLOCK (lane fp16-storage-1, 2026-11-29). The float32 predict names the model's float32 block the same
way (MODEL_RESIDENT_F32_MARK, the same record and token): served here from the same store under the model's identity
word, uploaded once at the first float32 predict since the parameters changed. Before, every float32 predict
allocated a device block and uploaded params_ (n_params floats) each call; now the first call uploads it once and
every later call uploads X (+ lengths) only.
"""
from sequence.ops import FP
from sequence.exec_device import DeviceExec
from autograd.model_descriptor import NativeModelRequest
from autograd.model import model_half_params_build
from autograd.model_description import parse_model
from autograd.model_execution import model_float_words
from sequence.perf3_seq_resident import (
    seq_resident_keeps, seq_resident_upload, seq_resident_lookup, seq_resident_adopt,
)
from sequence.perf3_seq_resident_words import SEQ_RESIDENT_HALF_KEY
from sequence.perf3_seq_resident import seq_resident_params  # lane fp16-storage-1


def model_resident_resolve(mut ex: DeviceExec, mut request: NativeModelRequest) raises -> Int:
    """A predict that names its block (float16, or float32: lane fp16-storage-1): addresses[1] becomes the block's
    device address and
    `request.resident` True. Returns the store key now PINNED (the caller calls seq_resident_unpin with it after
    the launches that read the block are queued, on every path), or 0 when no block is read this call (the request
    is left as it is: the predict uploads and rounds its own copy, as before)."""
    var token = request.resident_token
    var n = request.resident_count
    if not seq_resident_keeps(n) or len(request.addresses) < 2:
        return 0
    if not request.resident_half:
        # lane fp16-storage-1: the float32 block, params_ as it is, uploaded once (the store's own find-or-upload)
        var kept = seq_resident_params(ex, request.resident_owner, token, request.addresses[1], n)
        if kept == 0:
            return 0
        request.addresses[1] = kept
        request.resident = True
        return request.resident_owner
    var key = request.resident_owner + SEQ_RESIDENT_HALF_KEY
    var address = seq_resident_lookup(ex, key, token, n)
    if address < 0:
        return 0
    if address == 0:
        # the model's first float16 predict since its parameters last changed: the block is built once
        var spec = parse_model(request.program, model_float_words(request.floats))
        if spec.n_params != n:
            # the predict's own admission refuses it (model_predict_native _resident_admit)
            return 0
        var buf = seq_resident_upload(ex, request.addresses[1], n)
        try:
            # the plan's refusal (a layer with no float16 form) raises here with predict's own words
            model_half_params_build(ex, spec, FP(unsafe_from_address=Int(buf.unsafe_ptr())))
        except error:
            ex.ctx.synchronize()  # the queued upload finishes before the buffer goes
            raise error^
        address = seq_resident_adopt(ex, key, token, n, buf^)
        if address == 0:
            return 0
    request.addresses[1] = address
    request.resident = True
    return key
