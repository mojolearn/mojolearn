# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sliding-window inference of a fitted Sequential model over volumes larger than its input (lane nn-3d-infer,
2026-11-29): MONAI's sliding_window_inference with nnU-Net's mirror test-time augmentation, on the model's executor.

The model predicts one window: its sample is (C, *R) and its output (OC, *R) (a segmentation model ending in a
convolution). A volume (C, *S), 1 to 3 spatial axes, is padded to at least R on each axis (MONAI's symmetric pad,
padding_mode, cval), covered by windows of R stepping I = max(int(R (1 - overlap)), 1) voxels (the last window of an
axis ends on the volume's end), each window's prediction weighted by a constant or Gaussian importance map,
summed into one volume by the fixed-order accumulation of autograd/sliding_window_ops.mojo (its header states the
order that decides the bits), divided by the summed weights and cropped back to S.

LAUNCHES per call: 1 upload of the volumes, 1 weight map (or the caller's map uploaded), then per batch of at most
`batch` windows of one colour class: per mirror combination 1 extract + the model's forward + 1 flip-back add, then
1 blend; at the end 1 divide-and-crop and one download. Nothing runs per voxel, per window or per volume on the host:
the driver loops are over the colour classes (at most prod c_k), the batches of a class and the mirror combinations.
The windows of every volume of a class share each batch (volumes are batched together, not one after the other).

PRECISION. `model_sliding_window_native` reads the precision word once and selects `_swi_run[E, T]`, the one
specialisation of the whole call, never per patch or per launch: T = _ModelForwardTopology (float32) or
_HalfForwardTopology (float16, lane fp16-infer-2: each window predicted by the fp16 autocast forward of
Sequential.predict(dtype='float16'), its float16 weights the model's resident block on a device or rounded once a
call on the host). The importance map, the mirror sum, the blend and the division stay float32 (an accumulation:
autocast's float32 list); the blended result is rounded to float16 once, after FINISH, when the model's output is
float16, so the result holds float16 values as predict's does. The kernels of the blend are the float32 ones:
the only new arithmetic is that rounding (core/half_round.mojo, integer statements, the same words everywhere).
"""
from std.memory import bitcast
from sequence.exec_trait import Exec
from sequence.ops import FP, Args
from core.cast_in import CastIn
from autograd.tape import Tape
from autograd.cast_ops import upload_cast
from autograd.model import (
    ModelSpec, SPEC2_VERSION, MODEL_MAX_ROWS, model_seg_output, _model_forward_prepared, _ModelForwardTopology,
)
from autograd.model import (  # fp16-infer-2: the float16 window forward
    _ForwardTopology, _HalfForwardTopology, _half_round_into, model_half_round_params,
)
# lane p090n-kinds2: the block kinds' runtime (a window model with a fused block layer)
from autograd.model_blocks import LAYER_LM_HEAD
from autograd.nn_block_kinds import BlockKindRuntime, nbk_runtime_wanted, nbk_runtime_setup
from autograd.sliding_window_ops import (
    OP_SWI_WEIGHTS, OP_SWI_EXTRACT, OP_SWI_TTA, OP_SWI_BLEND, OP_SWI_FINISH,
    SWD_R, SWD_N, SWD_C, SWD_OC, SWD_PR, SWD_PSP, SWD_PS, SWD_AXIS, SWD_AXIS_WORDS, SWD_WORDS,
    SWA_R, SWA_S, SWA_SP, SWA_PAD, SWA_STEP, SWA_N, SWA_C,
    SWI_PAD_CONSTANT, SWI_PAD_CIRCULAR, SWI_PAD_REFLECT, SWI_BLEND_CONSTANT, SWI_BLEND_GAUSSIAN,
)
from autograd.nn_3d_infer_sabotage import (
    NN3D_SABOTAGE_SWI_FLIPBACK, NN3D_SABOTAGE_SWI_FLIPBACK_HOST, NN3D_SABOTAGE_SWI_WEIGHTS, NN3D_SABOTAGE_SWI_WEIGHTS_HOST,
)

#: the last option word of a MODEL_PREDICT call that is a sliding-window inference (autograd/model_execution.mojo
#: model_predict_native reads it on its refusal path only, so a predict of before makes the tests it made)
comptime SWI_MARK = 0x53574931
#: the precision word (SWI_OPT_PRECISION): float32, or float16 (lane fp16-infer-2)
comptime SWI_PRECISION_F32 = 0
comptime SWI_PRECISION_F16 = 1
#: option words of a sliding-window call (before SWI_MARK)
comptime SWI_OPT_N = 0           # volumes
comptime SWI_OPT_BATCH = 1       # windows a batch (sw_batch_size)
comptime SWI_OPT_RANK = 2        # spatial axes r, 1..3
comptime SWI_OPT_SIZE = 3        # S_0, S_1, S_2 (unused axes 1)
comptime SWI_OPT_STEP = 6        # I_0, I_1, I_2 (the window steps; unused 1)
comptime SWI_OPT_BLEND = 9       # SWI_BLEND_*
comptime SWI_OPT_DEN = 10        # den_0, den_1, den_2: -2 sigma_k^2 as float32 bits
comptime SWI_OPT_PAD = 13        # SWI_PAD_*
comptime SWI_OPT_CVAL = 14       # cval, float32 bits
comptime SWI_OPT_MIRROR = 15     # the mirror axes' bit mask (bit k = spatial axis k), 0 none
comptime SWI_OPT_PRECISION = 16  # SWI_PRECISION_*
comptime SWI_OPT_WEIGHTS = 17    # 1 when the caller gives the window's weight map (addresses[3])
comptime SWI_OPT_WORDS = 18


def swi_window_count(size: Int, window: Int, step: Int) -> Int:
    """Windows along an axis of `size` (>= window) at `step`: the first d with d * step + window >= size, plus one
    (MONAI's dense_patch_slices)."""
    if size <= window:
        return 1
    return (size - window + step - 1) // step + 1


def _swi_start(i: Int, size: Int, window: Int, step: Int) -> Int:
    var s = i * step
    return s if s < size - window else size - window


def swi_colours(size: Int, window: Int, step: Int, count: Int) -> Int:
    """The fewest colours c for which windows i and i + c never overlap along the axis (start(i + c) - start(i) >=
    window for every i): windows of one colour can be blended in one launch without two threads writing one word."""
    for c in range(1, count):  # driver-loop: over the axis's windows (geometry of the call, no data)
        var apart = True
        for i in range(count - c):  # driver-loop: over the axis's windows (geometry of the call, no data)
            if _swi_start(i + c, size, window, step) - _swi_start(i, size, window, step) < window:
                apart = False
                break
        if apart:
            return c
    return count


def swi_mirror_masks(axes: Int, r: Int) -> List[Int]:
    """The mirror combinations of test-time augmentation, in the order their predictions are summed: none first,
    then the subsets of the mirror axes by size, each size's subsets in itertools.combinations order of the axes
    (nnU-Net's _internal_maybe_mirror_and_predict). At most three axes, so at most eight combinations."""
    var out: List[Int] = [0]
    var listed = List[Int]()
    for k in range(r):  # small-loop(r: at most 3 axes): model structure
        if (axes >> k) & 1 == 1:
            listed.append(k)
    var m = len(listed)
    for a in range(m):  # small-loop(m: at most 3 axes): the subsets of one axis
        out.append(1 << listed[a])
    for a in range(m):  # small-loop(m: at most 3 axes): the subsets of two axes
        for c in range(a + 1, m):  # small-loop(m: at most 3 axes)
            out.append((1 << listed[a]) | (1 << listed[c]))
    if m == 3:
        out.append((1 << listed[0]) | (1 << listed[1]) | (1 << listed[2]))
    return out^


def swi_geometry(window: List[Int], sizes: List[Int], steps: List[Int], N: Int, C: Int, OC: Int,
                 pad: Int) raises -> List[Int]:
    """The geometry descriptor words (autograd/sliding_window_ops.mojo SWD_*) of windows `window` stepping `steps`
    over volumes `sizes` (one entry per spatial axis, 1 to 3), N volumes of C channels, OC output channels, padding
    mode `pad`. Refuses a padding the mode cannot make."""
    var r = len(window)
    if r < 1 or r > 3 or len(sizes) != r or len(steps) != r:
        raise Error("sliding window: 1 to 3 spatial axes, one size and one step each")
    var words = List[Int](length=SWD_WORDS, fill=0)
    var PR = 1
    var PS = 1
    var PSP = 1
    for k in range(r):  # small-loop(r: at most 3 axes): the call's geometry, no data
        var R = window[k]
        var S = sizes[k]
        var I = steps[k]
        if R < 1 or S < 1 or I < 1:
            raise Error("sliding window: window sizes, volume sizes and steps must be positive")
        var Sp = S if S > R else R
        var lo = (Sp - S) // 2
        if pad == SWI_PAD_REFLECT and Sp > S and (lo >= S or Sp - S - lo >= S):
            raise Error("sliding window: reflect padding needs a volume larger than half the missing window along "
                        + "every axis")
        if pad == SWI_PAD_CIRCULAR and Sp - S - lo > S:
            raise Error("sliding window: circular padding needs a volume at least as large as its padding")
        var n = swi_window_count(Sp, R, I)
        var base = SWD_AXIS + SWD_AXIS_WORDS * k
        words[base + SWA_R] = R
        words[base + SWA_S] = S
        words[base + SWA_SP] = Sp
        words[base + SWA_PAD] = lo
        words[base + SWA_STEP] = I
        words[base + SWA_N] = n
        words[base + SWA_C] = swi_colours(Sp, R, I, n)
        PR *= R
        PS *= S
        PSP *= Sp
    words[SWD_R] = r
    words[SWD_N] = N
    words[SWD_C] = C
    words[SWD_OC] = OC
    words[SWD_PR] = PR
    words[SWD_PSP] = PSP
    words[SWD_PS] = PS
    return words^


def _f32_of(word: Int) -> Float32:
    return bitcast[DType.float32](Int32(word))


def _swi_upload_words[E: Exec](mut ex: E, words: List[Int]) raises -> FP:
    """The geometry words on the executor as int32 bit patterns (read with rn_word), one upload."""
    var host = List[Float32](length=len(words), fill=Float32(0))
    for i in range(len(words)):  # small-loop(SWD_WORDS = 32 descriptor words): metadata, no data
        host[i] = bitcast[DType.float32](Int32(words[i]))
    var p = ex.alloc(len(words))
    ex.upload(p, FP(unsafe_from_address=Int(host.unsafe_ptr())), len(words))
    _ = len(host)  # keep-alive past the upload (Mojo frees a local at its last named use)
    return p


def model_sliding_window_native[E: Exec](
    mut ex: E, spec: ModelSpec, X: CastIn, Pin: FP, dst: FP, weights: FP, ip: List[Int], resident: Bool = False,
) raises -> Int:
    """The sliding-window inference of `spec` (parsed, its parameters Pin on the host) over the N volumes of X
    (rows: volumes, cols: C * prod S, row-major (C, *S)) into dst (N, OC * prod S); `ip` the option words above
    (SWI_MARK taken off), `weights` the caller's window weight map (prod R floats) when SWI_OPT_WEIGHTS is 1.
    Returns the words written. The precision word selects the one specialisation of the call. `resident`
    (admitted by the caller for this precision): Pin is the model's resident weight block of that precision."""
    if len(ip) != SWI_OPT_WORDS:
        raise Error("sliding window: " + String(SWI_OPT_WORDS) + " option words are required")
    if ip[SWI_OPT_PRECISION] == SWI_PRECISION_F32:
        return _swi_run[E, _ModelForwardTopology](ex, spec, X, Pin, dst, weights, ip, resident)
    if ip[SWI_OPT_PRECISION] == SWI_PRECISION_F16:
        return _swi_run[E, _HalfForwardTopology](ex, spec, X, Pin, dst, weights, ip, resident)
    raise Error("sliding window: precision must be float32 or float16")


def _swi_run[E: Exec, T: _ForwardTopology](
    mut ex: E, spec: ModelSpec, X: CastIn, Pin: FP, dst: FP, weights: FP, ip: List[Int], resident: Bool,
) raises -> Int:
    var last = spec.n_layers() - 1
    if spec.version != SPEC2_VERSION or last < 0 or not model_seg_output(spec.kinds[last], spec.out_shape[last]):
        raise Error("sliding window: the model must predict a window: give input_shape (channels, *spatial) and end "
                    + "the model on a convolution whose output keeps the spatial shape")
    var sample = spec.sample
    var o = spec.out_shape[last]
    var r = ip[SWI_OPT_RANK]
    if r < 1 or r > 3 or sample.ndim != r + 1 or o.ndim != r + 1:
        raise Error("sliding window: the model's samples must be (channels, *window) with 1 to 3 spatial axes")
    for k in range(r):  # small-loop(r: at most 3 axes): model structure
        if o.d[k + 1] != sample.d[k + 1]:
            raise Error("sliding window: the model's output must keep the window's spatial shape")
    var N = ip[SWI_OPT_N]
    var B = ip[SWI_OPT_BATCH]
    var C = sample.d[0]
    var OC = o.d[0]
    if N < 1 or B < 1 or N >= MODEL_MAX_ROWS:
        raise Error("sliding window: the number of volumes must be between 1 and 2^24 - 1 and sw_batch_size >= 1")
    var pad = ip[SWI_OPT_PAD]
    if pad < SWI_PAD_CONSTANT or pad > SWI_PAD_CIRCULAR:
        raise Error("sliding window: unknown padding mode")
    var blend = ip[SWI_OPT_BLEND]
    if blend != SWI_BLEND_CONSTANT and blend != SWI_BLEND_GAUSSIAN:
        raise Error("sliding window: unknown blend mode")
    # the geometry (call metadata, at most three axes)
    var window = List[Int]()
    var sizes = List[Int]()
    var steps = List[Int]()
    for k in range(r):  # small-loop(r: at most 3 axes): the call's geometry, no data
        window.append(sample.d[k + 1])
        sizes.append(ip[SWI_OPT_SIZE + k])
        steps.append(ip[SWI_OPT_STEP + k])
    var words = swi_geometry(window, sizes, steps, N, C, OC, pad)
    var PR = words[SWD_PR]
    var PS = words[SWD_PS]
    var PSP = words[SWD_PSP]
    var classes = 1
    for k in range(r):  # small-loop(r: at most 3 axes)
        classes *= words[SWD_AXIS + SWD_AXIS_WORDS * k + SWA_C]
    if X.rows != N or X.cols != C * PS:
        raise Error("sliding window: X must be (n_volumes, " + String(C) + ", *volume)")
    if spec.n_inputs != C * PR or spec.out_features() != OC * PR:
        raise Error("sliding window: the model's input and output must be one window")
    var masks = swi_mirror_masks(ip[SWI_OPT_MIRROR], r)
    var combos = len(masks)
    var topology = T(spec)
    comptime if T.HALF:
        # fp16-infer-2: a model with no float16 form is refused before anything is uploaded
        topology.half_check()
    # on the executor, once per call
    var desc = _swi_upload_words(ex, words)
    var dX = ex.alloc(N * C * PS)
    upload_cast(ex, dX, X)
    var P: FP
    comptime if T.HALF:
        # fp16-infer-2: the model's resident float16 block read in place, else this call's copy rounded once
        if resident:
            P = Pin
        else:
            P = ex.alloc(spec.n_params)
            ex.upload(P, Pin, spec.n_params)
            model_half_round_params(ex, P, topology)
    else:
        # fp16-storage-1: the model's resident float32 block read in place, else this call's copy
        if resident:
            P = Pin
        else:
            P = ex.alloc(spec.n_params)
            ex.upload(P, Pin, spec.n_params)
    var dW = ex.alloc(PR)
    if ip[SWI_OPT_WEIGHTS] == 1:
        ex.upload(dW, weights, PR)
    else:
        var wa = Args()
        wa.p0 = dW
        wa.p11 = desc
        wa.i0 = blend
        comptime if (NN3D_SABOTAGE_SWI_WEIGHTS and E.IS_DEVICE) or (NN3D_SABOTAGE_SWI_WEIGHTS_HOST and not E.IS_DEVICE):
            wa.i0 = SWI_BLEND_CONSTANT  # SABOTAGE (off in every build): the constant map for every mode
        wa.f1 = _f32_of(ip[SWI_OPT_DEN])
        wa.f2 = _f32_of(ip[SWI_OPT_DEN + 1])
        wa.f3 = _f32_of(ip[SWI_OPT_DEN + 2])
        ex.launch[OP_SWI_WEIGHTS](wa, PR)
    var num = ex.alloc(N * OC * PSP)   # zero-filled (alloc)
    var den = ex.alloc(N * PSP)
    var Bmax = B
    var patches = ex.alloc(Bmax * C * PR)
    var acc = ex.alloc(Bmax * OC * PR)
    var tape = Tape()
    # lane p090n-kinds2: the block kinds' runtime, as model_predict makes it, only for a description that has
    # them (one scan of the layer codes a call; every other window model makes none)
    var blocks = BlockKindRuntime()
    if nbk_runtime_wanted(spec.kinds, spec.xargs, LAYER_LM_HEAD):
        nbk_runtime_setup(blocks, ex, spec.kinds, spec.xargs, spec.param_off, LAYER_LM_HEAD, False)
        topology.set_blocks(Int(MutPointer(to=blocks)))
    var cval = _f32_of(ip[SWI_OPT_CVAL])
    for cls in range(classes):  # driver-loop: over the colour classes (geometry, at most prod c_k)
        # the class's members per volume: prod over axes of the windows of its colour
        var members = 1
        var div = classes
        for k in range(r):  # small-loop(r: at most 3 axes): the class's colours
            var ck = words[SWD_AXIS + SWD_AXIS_WORDS * k + SWA_C]
            div //= ck
            var colour = (cls // div) % ck
            var nk = words[SWD_AXIS + SWD_AXIS_WORDS * k + SWA_N]
            members *= (nk - colour + ck - 1) // ck
        var total = N * members
        var j0 = 0
        while j0 < total:  # driver-loop: over the class's batches (bounded window scratch)
            var b = Bmax if j0 + Bmax <= total else total - j0
            for which in range(combos):  # driver-loop: over the mirror combinations (at most 8)
                var ea = Args()
                ea.p0 = dX
                ea.p1 = patches
                ea.p11 = desc
                ea.i0 = cls
                ea.i1 = j0
                ea.i3 = masks[which]
                ea.i4 = pad
                ea.i5 = members
                ea.f0 = cval
                ex.launch[OP_SWI_EXTRACT](ea, b * C * PR)
                tape.reset()
                var x = tape.variable(ex, patches, b, C * PR, False)
                var out = _model_forward_prepared(tape, ex, spec, P, P, x, False, UInt64(0), 0, topology)
                var ta = Args()
                ta.p0 = acc
                ta.p1 = tape.value(out)
                ta.p11 = desc
                ta.i3 = masks[which]
                comptime if (NN3D_SABOTAGE_SWI_FLIPBACK and E.IS_DEVICE) or (NN3D_SABOTAGE_SWI_FLIPBACK_HOST and not E.IS_DEVICE):
                    ta.i3 = 0  # SABOTAGE (off in every build): the mirrored predictions are not flipped back
                ta.i4 = 1 if which == 0 else 0
                ex.launch[OP_SWI_TTA](ta, b * OC * PR)
            var ba = Args()
            ba.p0 = acc
            ba.p1 = dW
            ba.p2 = num
            ba.p3 = den
            ba.p11 = desc
            ba.i0 = cls
            ba.i1 = j0
            ba.i2 = combos
            ba.i5 = members
            ex.launch[OP_SWI_BLEND](ba, b * PR)
            j0 += b
    var result = ex.alloc(N * OC * PS)
    var fa = Args()
    fa.p0 = num
    fa.p1 = den
    fa.p2 = result
    fa.p11 = desc
    ex.launch[OP_SWI_FINISH](fa, N * OC * PS)
    comptime if T.HALF:
        # fp16-infer-2: the blended float32 result rounded to float16 once (the model's output is float16), one
        # launch; a model ending in a float32-list layer keeps float32
        if topology.half_final():
            _half_round_into(ex, result, result, N * OC * PS)
    ex.sync()
    ex.download(dst, result, N * OC * PS)
    blocks.release(ex)  # p090n-kinds2 (named here: the runtime lives past the last window's run)
    tape.release(ex)
    return N * OC * PS
