# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE LINEAR TRANSFORMS (lane w882, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d),
T4 group r4). A function y = A x linear in x has the gradient A^T G, and here A^T is always the same family of maps
again: a transform the other way, a filter run backwards, a convolution for a correlation. So every rule is made of the
adjoints of the session's own transforms (codes 265..268) and the library's own functions as nodes, and no rule holds a
matrix.

COMPLEX VALUES are pairs (a last axis of 2), and the gradient of a pair is (dL/dre, dL/dim), so the adjoint of a complex
map is its conjugate transpose. Which form an input had is read from the shapes: an output of the input's rank plus one
came from real values.

THE FOURIER FAMILY (scipy.fft), * the conjugate:
  fft, ifft, rfft,      the passes of the transform in the reverse order, each the session operation's own derivative
  irfft and n-d forms   (x_fft/fft_rule.mojo, the one derivation of these adjoints, run by autograd/spectral_api.mojo
                        `spx_adjoint`: the steps of the tape's own backward; lanes w886, w1119), so a function node's gradient is the session operation's word for word
  hfft x = irfft x*     A^T, then *;   ihfft x = (rfft x)*   *, then A^T   (their norms are the other direction's)
  dct, dst and inverses with D a scaling of the first and last place (r2r_body.mojo's definitions): I: C1^T = D C1 D^-1;
                        II^T = III D(2 at the first place; a sine: at the last one); III^T = D(1/2) II; IV^T = IV;
                        the sine I^T = I; orthogonalize scales the ends by sqrt 2 before (I, III) and 1 / sqrt 2 after
                        (I, II), which change places
  fht, ifht             a circulant map read backwards between two diagonal ones that differ by a constant: symmetric, so
                        the transform is its own adjoint
  fftshift, ifftshift   each the adjoint of the other

THE FILTERS (scipy.signal), zero initial state (with zi there is no rule):
  lfilter(b, a, x)      Y = B(z) / A(z) X: dx = the filter run backwards over G; with R = 1 / A(z) run backwards over G,
                        db_k = sum R[n] x[n - k], da_k = -sum R[n] y[n - k]  (over every line of x)
  sosfilt(sos, x)       the same per section, from the last one to the first; the a0 of a section is the constant 1: 0
  convolve, correlate, fftconvolve, oaconvolve   real inputs: G laid where the mode took it from the full convolution (along
                        a paired axis too, of which 'same' keeps in1's extent), then d in1 = G correlated with in2 and
                        d in2 = G correlated with in1 (correlate: in2 read backwards), by the function the caller named; an
                        input repeated along a paired axis takes the sum over it

WIDTHS. A design's coefficients are float64 and reach the backward as float32, the session's width. Nothing is lost by it
where a[0] is 1, which every design answers and sosfilt demands: the filters themselves run on each coefficient divided by
a[0] in float64 and rounded once to float32 (signal/fn_entry.mojo `_lfilter`, `_sosfilt`), and those are the very words the
backward reads. For another a[0] the backward divides rounded words: two roundings more, so a coefficient of the filter it
runs is within 2^-23 of its size of the forward's (the forward's own rounding is 2^-24). Every other function here computes
in float32. An integer argument is read as its values.

NO RULE (the node refuses by name; `fn_linear_words` says what is served): a filter given zi, whose states are a second
input and output; a complex convolution.

CARE: once per node and set of shapes; the loops are over transformed axes, sections and arguments. State: none.
Unsafe memory operations: none."""
from core.d64_words import dsqrt64  # the owned float64 sqrt: a host number that enters the gradient's bits
from autograd.rankn import ShapeN
from autograd.function_rule_kit import (
    RuleProgram, RuleCall, RuleBuild, rule_mark, rule_axes_text, rule_number_text,
)
from x_fft.fft_rule import fft_adjoint_pass

#: the rules' numbers in the table of autograd/function_rules.mojo: 8840 .. 8859
comptime FN_RULE_LINEAR_FIRST = 8840
comptime FN_RULE_LINEAR_LAST = 8847
comptime _FOURIER = 8840    # fft, ifft, rfft, irfft, hfft, ihfft and their n-d forms
comptime _COSINE = 8841     # dct, idct, dst, idst and their n-d forms
comptime _HANKEL = 8842     # fht, ifht
comptime _SHIFT = 8843      # fftshift, ifftshift
comptime _LFILTER = 8844
comptime _SOSFILT = 8845
comptime _CONVOLVE = 8846   # convolve, correlate
comptime _FFTCONVOLVE = 8847  # fftconvolve, oaconvolve

#: the adjoint of a session transform over one axis (autograd/spectral_session.mojo OPS_SPX_ADJOINT plus the transform's
#: kind; not imported: it imports the tape), the kinds (autograd/spectral_api.mojo SPX_*) and their norm words
comptime _OP_ADJOINT = 265
comptime _KIND_FFT = 0
comptime _KIND_IFFT = 1
comptime _KIND_RFFT = 2
comptime _KIND_IRFFT = 3
comptime _BACKWARD = 0
comptime _ORTHO = 1
comptime _FORWARD = 2


def fn_linear_find(name: String) -> Int:
    """The rule of the linear transform `name`, -1 for none. Once per function node per session."""
    if name.startswith("fft."):
        if (name == "fft.fft" or name == "fft.ifft" or name == "fft.rfft" or name == "fft.irfft" or name == "fft.hfft"
                or name == "fft.ihfft" or name == "fft.fftn" or name == "fft.ifftn" or name == "fft.rfftn"
                or name == "fft.irfftn" or name == "fft.hfftn" or name == "fft.ihfftn" or name == "fft.fft2"
                or name == "fft.ifft2" or name == "fft.rfft2" or name == "fft.irfft2" or name == "fft.hfft2"
                or name == "fft.ihfft2"):
            return _FOURIER
        if (name == "fft.dct" or name == "fft.idct" or name == "fft.dst" or name == "fft.idst" or name == "fft.dctn"
                or name == "fft.idctn" or name == "fft.dstn" or name == "fft.idstn"):
            return _COSINE
        if name == "fft.fht" or name == "fft.ifht":
            return _HANKEL
        if name == "fft.fftshift" or name == "fft.ifftshift":
            return _SHIFT
        return -1
    if not name.startswith("signal."):
        return -1
    if name == "signal.lfilter":
        return _LFILTER
    if name == "signal.sosfilt":
        return _SOSFILT
    if name == "signal.convolve" or name == "signal.correlate":
        return _CONVOLVE
    if name == "signal.fftconvolve" or name == "signal.oaconvolve":
        return _FFTCONVOLVE
    return -1


def fn_linear_words(name: String) -> String:
    """What the rule of the linear transform `name` serves, for the refusal of what it does not; empty: every argument, or
    a function without a rule. Error path only."""
    if fn_linear_find(name) == _FOURIER:  # lane w1471
        # (lane w1478, lane w1471's note 1: a complex answer of a float64 call is a float64 tensor of pairs whether or not pairs=True
        # was said: autograd/ops_api.mojo `_function_tensor`; the half sentence that asked for pairs=True is gone)
        return String(". A call with dtype='float64' has float64 gradients where x is a float64 tensor"
                      ": cast x, Session.to(x, 'float64'), or leave dtype to its default to differentiate it")
    if name == "signal.lfilter":
        return String(". Its rule serves b, a and x of a filter that starts at rest (no zi)")
    if name == "signal.sosfilt":
        return String(". Its rule serves sos and x of a filter that starts at rest (no zi)")
    if name == "signal.convolve" or name == "signal.correlate" or name == "signal.fftconvolve" or name == "signal.oaconvolve":
        return String(". Its rule serves in1 and in2, real arrays of one dimension or more")
    return String("")


def fn_linear_wide(rule: Int) -> Bool:
    """Whether the rule serves a float64 call (autograd/rule_door.mojo RULE_T_WIDE): the Fourier transforms and the shifts."""
    return rule == _FOURIER or rule == _SHIFT


def fn_linear_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments (module note). `_FOURIER` and `_SHIFT` serve a
    float64 call too (`fn_linear_wide`)."""
    if call.output != 0:
        return False
    if rule == _LFILTER:
        return _lfilter(call, r)
    if rule == _SOSFILT:
        return _sosfilt(call, r)
    if rule == _CONVOLVE or rule == _FFTCONVOLVE:
        return _convolve(call, r, rule == _FFTCONVOLVE)
    # the transforms of one array
    if len(call.array_keys) != 1 or call.in_ids[0]:
        return False
    if rule == _FOURIER:
        return _fourier(call, r)
    if rule == _COSINE:
        return _cosine(call, r)
    if rule == _HANKEL:
        return _hankel(call, r)
    return _shift(call, r)


# ---------------------------------------------------------------- shared steps

def _norm_word(call: RuleCall) -> Int:
    var word = call.text("norm", String("backward"))
    if word == "ortho":
        return _ORTHO
    if word == "forward":
        return _FORWARD
    return _BACKWARD


def _other_norm(norm: Int) -> Int:
    """The norm that gives a transform the other way the same scale."""
    if norm == _ORTHO:
        return _ORTHO
    return _FORWARD if norm == _BACKWARD else _BACKWARD


def _axes_of(call: RuleCall, several: Bool, two: Bool, rank: Int, mut axes: List[Int], mut lengths: List[Int]) -> Bool:
    """The transformed axes (from 0) and the length each was given (-1: the array's own), as SciPy reads axis and n, or
    axes and s. False: axes that are not `rank`'s, or one named twice."""
    axes.clear()
    lengths.clear()
    if not several:
        axes.append(call.whole("axis", -1))
        lengths.append(call.whole("n", -1))
    else:
        axes = call.whole_list("axes")
        lengths = call.whole_list("s")
        if len(axes) == 0:
            var count = rank
            if two:
                count = 2
            elif len(lengths) > 0:
                count = len(lengths)
            for k in range(count):  # small-loop(the transformed axes: at most 8)
                axes.append(rank - count + k)
        if len(lengths) == 0:
            for _ in range(len(axes)):  # small-loop(as above)
                lengths.append(-1)
    if len(lengths) != len(axes):
        return False
    for k in range(len(axes)):  # small-loop(as above)
        if axes[k] < 0:
            axes[k] += rank
        if axes[k] < 0 or axes[k] >= rank:
            return False
        for j in range(k):  # small-loop(as above)
            if axes[j] == axes[k]:
                return False
    return len(axes) > 0


def _conjugate(mut p: RuleProgram, v: Int) raises -> Int:
    """The pairs of v with their imaginary parts negated."""
    return p.ends(v, -1, Float32(1), Float32(1), Float32(-1))


def _real_part(mut p: RuleProgram, v: Int) raises -> Int:
    var part = p.narrow(v, -1, 0, 1)
    var dims = p.dims(v)
    _ = dims.pop()
    return p.reshape(part, dims)


# ---------------------------------------------------------------- the transforms

def _pass_back_wide(mut p: RuleProgram, g: Int, kind: Int, norm: Int, axis: Int, n: Int, before: List[Int]) raises -> Int:
    """The adjoint of one pass on float64 numbers (lane w1471), by the public transforms with dtype='float64': the session's own adjoint
    (`_OP_ADJOINT`) is a float32 operation. The derivation and its weights are x_fft/fft_rule.mojo's, and the other direction's norm gives
    the same scale. `before`: the logical array that the forward's pass read."""
    var other = _other_norm(norm)
    var scaled = String("ortho") if other == _ORTHO else (String("forward") if other == _FORWARD else String("backward"))
    var members = (rule_mark(String("x"), 0) + ", \"axis\": " + String(axis) + ", \"n\": " + String(n) + ", \"norm\": \"" + scaled
                   + "\", \"pairs\": true, \"dtype\": \"float64\"")
    var weights = fft_adjoint_pass(kind)
    var dims = before.copy()
    if kind == _KIND_RFFT:  # (an odd length has no Nyquist term: its last one is an interior one)
        var halved = p.ends(g, axis, Float32(1), weights[1], weights[1] if n % 2 == 1 else Float32(1))
        dims[axis] = n
        return p.fit(p.call(String("fft.irfft"), [halved], members, dims), axis, before[axis])
    dims.append(2)
    if kind == _KIND_IRFFT:
        dims[axis] = n // 2 + 1
        var terms = p.call(String("fft.rfft"), [g], members, dims)
        return p.fit(p.ends(terms, axis, Float32(1), weights[2], weights[2] if n % 2 == 1 else Float32(1)), axis, before[axis])
    dims[axis] = n
    return p.fit(p.call(String("fft.ifft") if kind == _KIND_FFT else String("fft.fft"), [g], members, dims), axis, before[axis])


def _fourier(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    if (call.text("dtype", String("")) == "float64") != call.wide:  # (a float64 transform's answer is a float64 tensor)
        return False
    # the name: h (Hermitian) and i (inverse) before `fft`, r (real) beside it, 2 or n after it
    var name = call.name.copy()
    var several = name.endswith("n") or name.endswith("2")
    var hermitian_in = name.startswith("fft.hfft")
    var hermitian_out = name.startswith("fft.ihfft")
    var real_in = name.startswith("fft.rfft") or hermitian_out
    var real_out = name.startswith("fft.irfft") or hermitian_in
    var inverse = name.startswith("fft.ifft")
    var in_rank = call.in_shapes[0].ndim
    var out_rank = call.out_shape.ndim
    # the logical rank, and whether x itself was real
    var rank = out_rank if real_out else out_rank - 1
    var x_real = in_rank == rank
    if rank < 1 or (not x_real and in_rank != rank + 1) or (real_in and not x_real):
        return False
    var axes = List[Int]()
    var lengths = List[Int]()
    # (the 2-D forms' default axes are the last two; an axes of None given in words is every axis, as SciPy's)
    if not _axes_of(call, several, name.endswith("2") and not call.named("axes"), rank, axes, lengths):
        return False
    var norm = _norm_word(call)
    if hermitian_in or hermitian_out:
        norm = _other_norm(norm)
    var last = len(axes) - 1
    # the forward's passes in its own order (numpy's: the inverse real transform last, every other one from the last axis
    # to the first): the kind, the axis and the length of each, and the logical array it read
    var kinds = List[Int]()
    var places = List[Int]()
    var sizes = List[Int]()
    var before = List[List[Int]]()
    var cur = List[Int]()
    for d in range(rank):  # small-loop(the logical array's axes: at most 7)
        cur.append(call.in_shapes[0].d[d])
    for j in range(len(axes)):  # small-loop(the transformed axes: at most 7)
        var k = j if real_out else last - j
        var axis = axes[k]
        var kind = _KIND_IFFT if inverse or real_out else _KIND_FFT
        var n = call.out_shape.d[axis]
        if k == last and real_in:
            kind = _KIND_RFFT
            n = lengths[last] if lengths[last] > 0 else cur[axis]
        elif k == last and real_out:
            kind = _KIND_IRFFT
        kinds.append(kind)
        places.append(axis)
        sizes.append(n)
        before.append(cur.copy())
        cur[axis] = n // 2 + 1 if kind == _KIND_RFFT else n
    var v = r.gradient()
    if hermitian_out:
        v = _conjugate(r.backward, v)
    for back in range(len(kinds)):  # small-loop(the passes, the last first)
        var j = len(kinds) - 1 - back
        if call.wide:
            v = _pass_back_wide(r.backward, v, kinds[j], norm, places[j], sizes[j], before[j])
            continue
        var words: List[Int] = [norm, places[j], sizes[j]]
        for d in range(rank):  # small-loop(as above)
            words.append(before[j][d])
        var dims = before[j].copy()
        if kinds[j] != _KIND_RFFT:
            dims.append(2)
        v = r.backward.node(_OP_ADJOINT + kinds[j], [v], words, fft_adjoint_pass(kinds[j]), ShapeN.of(dims))
    if hermitian_in:
        v = _conjugate(r.backward, v)
    if not real_in and x_real:
        v = _real_part(r.backward, v)
    r.give(0, v)
    return True


def _cosine(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var name = call.name.copy()
    var several = name.endswith("n")
    var inverse = name.startswith("fft.i")
    var sine = name.find("dst") >= 0
    var kind = call.whole("type", 2)
    if kind < 1 or kind > 4:
        return False
    if inverse and (kind == 2 or kind == 3):
        kind = 5 - kind  # the inverse of type II is type III, scaled
    var norm = _norm_word(call)
    var ends = call.truth("orthogonalize", norm == _ORTHO)
    var rank = call.in_shapes[0].ndim - (1 if call.complex else 0)
    var axes = List[Int]()
    var lengths = List[Int]()
    if rank < 1 or call.out_shape.ndim != call.in_shapes[0].ndim:
        return False
    if not _axes_of(call, several, False, rank, axes, lengths):
        return False
    var v = r.gradient()
    var root = Float32(1.4142135623730951)
    var half_root = Float32(0.7071067811865476)
    for k in range(len(axes)):  # small-loop(the transformed axes: at most 8)
        var axis = axes[k]
        var n = call.out_shape.d[axis]
        # y = scale W_after C W_before x, so A^T G = scale W_before C^T W_after G, and C^T = post C_t pre
        var first_in = Float32(1)
        var middle_in = Float32(1)
        var last_in = Float32(1)
        var first_out = Float32(1)
        var middle_out = Float32(1)
        var last_out = Float32(1)
        var other = kind
        if kind == 1 and not sine:
            middle_in = Float32(0.5)
            middle_out = Float32(2)
            if ends:
                first_in = half_root
                last_in = half_root
                first_out = root
                last_out = root
        elif kind == 2:
            other = 3
            var end = Float32(2) * (half_root if ends else Float32(1))
            if sine:
                last_in = end
            else:
                first_in = end
        elif kind == 3:
            other = 2
            var end = Float32(0.5) * (root if ends else Float32(1))
            if sine:
                last_out = end
            else:
                first_out = end
        var size = 2 * n
        if kind == 1:
            size = 2 * (n + 1) if sine else 2 * (n - 1)
        var scale = Float32(1)
        if norm == _ORTHO:
            scale = Float32(1.0 / dsqrt64(Float64(size)))
        elif (norm == _FORWARD) != inverse:
            scale = Float32(1.0 / Float64(size))
        v = r.backward.ends(v, axis, first_in, middle_in, last_in)
        var shape = r.backward.dims(v)
        v = r.backward.call(String("fft.dst") if sine else String("fft.dct"), [v],
                            rule_mark(String("x"), 0) + ", \"type\": " + String(other) + ", \"axis\": " + String(axis)
                            + ", \"norm\": \"backward\", \"orthogonalize\": false", shape)
        v = r.backward.ends(v, axis, first_out, middle_out, last_out)
        v = r.backward.scale(v, scale)
        v = r.backward.fit(v, axis, call.in_shapes[0].d[axis])
    r.give(0, v)
    return True


def _hankel(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var array = String("a") if call.name == "fft.fht" else String("A")
    if call.array(array) != 0:
        return False
    var members = rule_mark(array, 0)
    var names: List[String] = [String("dln"), String("mu"), String("offset"), String("bias")]
    for k in range(len(names)):  # small-loop(the transform's four numbers)
        var at = call.at(names[k])
        if at >= 0:
            members += ", \"" + names[k] + "\": " + rule_number_text(call.values[at])
    var g = r.gradient()
    var shape = r.backward.dims(g)
    var v = r.backward.call(call.name, [g], members, shape)
    r.give(0, v)
    return True


def _shift(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var rank = call.in_shapes[0].ndim - (1 if call.complex else 0)
    var axes = call.whole_list("axes")
    if len(axes) == 0:
        for k in range(rank):  # small-loop(the array's axes: at most 8)
            axes.append(k)
    for k in range(len(axes)):  # small-loop(the shifted axes: at most 8)
        if axes[k] < 0:
            axes[k] += rank
        if axes[k] < 0 or axes[k] >= rank:
            return False
    var g = r.gradient()
    if len(axes) > 0:
        var shape = r.backward.dims(g)
        g = r.backward.call(String("fft.ifftshift") if call.name == "fft.fftshift" else String("fft.fftshift"), [g],
                            rule_mark(String("x"), 0) + ", \"axes\": " + rule_axes_text(axes), shape)
    r.give(0, g)
    return True


# ---------------------------------------------------------------- the filters

def rule_filter_back(mut p: RuleProgram, b: Int, a: Int, v: Int, axis: Int) raises -> Int:
    """The adjoint of lfilter(b, a, .) with a zero initial state, on v: the filter run from the end of `axis`."""
    var line: List[Int] = [axis]
    var backwards = p.flip(v, line)
    var shape = p.dims(v)
    var members = (rule_mark(String("b"), 0) + ", " + rule_mark(String("a"), 1) + ", " + rule_mark(String("x"), 2)
                   + ", \"axis\": " + String(axis))
    var filtered = p.call(String("signal.lfilter"), [b, a, backwards], members, shape)
    return p.flip(filtered, line)


def _lines(mut p: RuleProgram, v: Int, axis: Int) raises -> Int:
    """v as (1, lines, 1, n): every line along `axis`, in one image of `lines` channels."""
    var order = List[Int]()
    for k in range(p.rank(v)):  # small-loop(the array's axes: at most 8)
        if k != axis:
            order.append(k)
    order.append(axis)
    var n = p.dim(v, axis)
    var count = p.shapes[v].count() // n
    var last = p.permute(v, order)
    return p.reshape(last, [1, count, 1, n])


def _lagged(mut p: RuleProgram, weights: Int, x: Int, axis: Int, lags: Int) raises -> Int:
    """(lags,): value k is the sum over n and over every line of weights[n] x[n - k], x being 0 before its start. One
    convolution of the lines of x, `lags` - 1 zeros before them, with the lines of `weights`; its places run from the
    longest lag to 0."""
    var kernel = _lines(p, weights, axis)
    var image = p.pad(_lines(p, x, axis), 3, lags - 1, 0)
    var sums = p.conv2d(image, kernel)
    var ordered = p.flip(sums, [3])
    return p.reshape(ordered, [lags])


def _lfilter(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ib = call.array("b")
    var ia = call.array("a")
    var ix = call.array("x")
    if len(call.array_keys) != 3 or ib < 0 or ia < 0 or ix < 0:
        return False
    if call.in_shapes[ix].ndim < 1:
        return False
    var axis = call.whole("axis", -1)
    if axis < 0:
        axis += call.in_shapes[ix].ndim
    var b = r.keep_input(ib) if r.wants(ix) else -1
    var a = r.keep_input(ia)
    var x = r.keep_input(ix) if r.wants(ib) else -1
    var y = r.keep_answer() if r.wants(ia) else -1
    var g = r.gradient()
    if r.wants(ix):
        var dx = rule_filter_back(r.backward, b, a, g, axis)
        r.give(ix, dx)
    if r.wants(ib) or r.wants(ia):
        var one = r.backward.full([1], Float32(1))
        var back = rule_filter_back(r.backward, one, a, g, axis)
        if r.wants(ib):
            x = r.backward.values(x, call.in_ids[ix])
            var db = _lagged(r.backward, back, x, axis, call.in_shapes[ib].count())
            db = r.backward.reshape(db, call.in_shapes[ib].dims())
            r.give(ib, db)
        if r.wants(ia):
            var da = _lagged(r.backward, back, y, axis, call.in_shapes[ia].count())
            da = r.backward.scale(da, Float32(-1))
            da = r.backward.reshape(da, call.in_shapes[ia].dims())
            r.give(ia, da)
    return True


def _sosfilt(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ic = call.array("sos")
    var ix = call.array("x")
    if len(call.array_keys) != 2 or ic < 0 or ix < 0:
        return False
    if call.in_shapes[ix].ndim < 1:
        return False
    var axis = call.whole("axis", -1)
    if axis < 0:
        axis += call.in_shapes[ix].ndim
    var sections = call.in_shapes[ic].count() // 6  # (six numbers in one dimension are one section)
    var members = rule_mark(String("sos"), 0) + ", " + rule_mark(String("x"), 1) + ", \"axis\": " + String(axis)
    var sos = r.keep_input(ic)
    if not r.wants(ic):
        # the whole cascade run backwards, in one call
        var g = r.gradient()
        var line: List[Int] = [axis]
        var backwards = r.backward.flip(g, line)
        var shape = r.backward.dims(g)
        var filtered = r.backward.call(String("signal.sosfilt"), [sos, backwards], members, shape)
        var dx = r.backward.flip(filtered, line)
        r.give(ix, dx)
        return True
    var x = r.keep_input(ix)
    var y = r.keep_answer()
    var g = r.gradient()
    sos = r.backward.reshape(sos, [sections, 6])
    x = r.backward.values(x, call.in_ids[ix])
    # what goes into each section, and the answer of the last one
    var signals: List[Int] = [x]
    for s in range(sections - 1):  # small-loop(the filter's sections: a handful)
        var row = r.backward.narrow(sos, 0, s, 1)
        var shape = r.backward.dims(x)
        var passed = r.backward.call(String("signal.sosfilt"), [row, signals[s]], members, shape)
        signals.append(passed)
    signals.append(y)
    var rows = List[Int](length=sections, fill=0)
    var one = r.backward.full([1], Float32(1))
    var zero = r.backward.full([1], Float32(0))
    for back in range(sections):  # small-loop(as above, from the last section to the first)
        var s = sections - 1 - back
        var row = r.backward.narrow(sos, 0, s, 1)
        var b = r.backward.reshape(r.backward.narrow(row, 1, 0, 3), [3])
        var a = r.backward.reshape(r.backward.narrow(row, 1, 3, 3), [3])
        var through = rule_filter_back(r.backward, one, a, g, axis)
        var db = _lagged(r.backward, through, signals[s], axis, 3)
        var da = _lagged(r.backward, through, signals[s + 1], axis, 3)
        var tail = r.backward.narrow(da, 0, 1, 2)
        tail = r.backward.scale(tail, Float32(-1))
        var line = r.backward.join([db, zero, tail], 0)
        rows[s] = r.backward.reshape(line, [1, 6])
        if s > 0 or r.wants(ix):
            g = rule_filter_back(r.backward, b, a, g, axis)
    var table = r.backward.reshape(r.backward.join(rows, 0), call.in_shapes[ic].dims())
    r.give(ic, table)
    r.give(ix, g)
    return True


def _convolve(call: RuleCall, mut r: RuleBuild, by_axes: Bool) raises -> Bool:
    """in1 and in2 of one rank, every axis convolved (`by_axes`: those of `axes`, the others paired, an extent of 1
    repeated)."""
    var i1 = call.array("in1")
    var i2 = call.array("in2")
    if len(call.array_keys) != 2 or i1 < 0 or i2 < 0 or call.complex:
        return False
    var s1 = call.in_shapes[i1].dims()
    var s2 = call.in_shapes[i2].dims()
    var rank = len(s1)
    if rank < 1 or len(s2) != rank or call.out_shape.ndim != rank:
        return False
    var axes = call.whole_list("axes") if by_axes else List[Int]()
    if len(axes) == 0:
        for k in range(rank):  # small-loop(the arrays' axes: at most 8)
            axes.append(k)
    for k in range(len(axes)):  # small-loop(as above)
        if axes[k] < 0:
            axes[k] += rank
        if axes[k] < 0 or axes[k] >= rank:
            return False
    var reversed_in2 = call.name == "signal.correlate"  # correlate is the convolution with in2 read backwards
    var mode = call.text("mode", String("full"))
    var first = r.keep_input(i1) if r.wants(i2) else -1
    var second = r.keep_input(i2) if r.wants(i1) else -1
    var g = r.gradient()
    if r.wants(i2):
        first = r.backward.values(first, call.in_ids[i1])
    if r.wants(i1):
        second = r.backward.values(second, call.in_ids[i2])
    # G where the mode took it from the full convolution
    for d in range(rank):  # small-loop(the arrays' axes: at most 8)
        var full = s1[d] + s2[d] - 1
        var before = 0
        if d not in axes:
            # a paired axis: an extent of 1 is repeated, and 'same' keeps the middle in1's extent of it
            full = max(s1[d], s2[d])
            before = (full - call.out_shape.d[d]) // 2
        elif mode == "same":
            before = (s2[d] - 1) // 2
        elif mode == "valid":
            before = min(s1[d], s2[d]) - 1
        g = r.backward.pad(g, d, before, full - before - call.out_shape.d[d])
    var settings = String(", \"mode\": \"valid\"")
    if by_axes:
        settings += ", \"axes\": " + rule_axes_text(axes)
    elif call.is_text("method"):
        settings += ", \"method\": \"" + call.text("method", String("auto")) + "\""
    if r.wants(i1):
        # sum over k of G[k] in2[k - i]: the correlation with in2, that is the convolution with in2 read backwards
        var d1 = _slide(r.backward, call.name, g, second, axes, s1, by_axes, not reversed_in2, settings)
        r.give(i1, d1)
    if r.wants(i2):
        var d2 = _slide(r.backward, call.name, g, first, axes, s2, by_axes, True, settings)
        if reversed_in2:
            d2 = r.backward.flip(d2, axes)
        r.give(i2, d2)
    return True


def _slide(
    mut p: RuleProgram, name: String, g: Int, other: Int, axes: List[Int], wanted: List[Int], by_axes: Bool,
    correlate: Bool, settings: String,
) raises -> Int:
    """The full gradient g correlated (or convolved) with `other` where they overlap whole: `wanted`'s extents along
    `axes`, g's along the others. `by_axes`: by the caller's own `name`, so a long signal convolved in blocks
    (oaconvolve) is differentiated in blocks."""
    var dims = p.dims(g)
    for k in range(len(axes)):  # small-loop(the convolved axes: at most 8)
        dims[axes[k]] = wanted[axes[k]]
    var members = rule_mark(String("in1"), 0) + ", " + rule_mark(String("in2"), 1) + settings
    if by_axes:
        var kernel = p.flip(other, axes) if correlate else other
        return p.call(name, [g, kernel], members, dims)
    return p.call(String("signal.correlate") if correlate else String("signal.convolve"), [g, other], members, dims)
