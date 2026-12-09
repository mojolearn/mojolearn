# SPDX-License-Identifier: Apache-2.0
"""ops.Session's convolutions, pools, resizes, extra operations and Sequential-layer operations at the Python
boundary: what the old package's bindings/mojolearn/tests/test_session_ops_{conv,extra,pool,resize,rest}_boundary.py
(last at e8b04101e1^) checked there and no current file did (audit parity-tests E, chunk 7): PyTorch's parameter
names and defaults, the admission of an int or a per-axis tuple and of the padding words, the refusals in the core's
words with their exception classes, the returned shapes, a captured Program saved and loaded again, a pool inside a
scan cell and a custom operation, pad's constant call, and create_graph through a layer node.

The values and gradients are the native checks src/checks/native_tests/session_ops_{conv,extra,pool,resize,rest}.mojo
(float64 oracles, central differences, Sequential's layers word for word). No expected value is computed with NumPy:
NumPy only lays out inputs; expected values are the literals the old tests asserted or equalities of two calls.
PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import inspect

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

ops = ml.ops


# ---------------------------------------------------------------- parameter names (PyTorch's)

_CONV = ["self", "x", "weight", "bias", "stride", "padding", "dilation", "groups"]
_TRANSPOSE = ["self", "x", "weight", "bias", "stride", "padding", "output_padding", "groups", "dilation"]
_MAX = ["self", "x", "kernel_size", "stride", "padding", "dilation", "ceil_mode", "return_indices"]
_AVG = ["self", "x", "kernel_size", "stride", "padding", "ceil_mode", "count_include_pad", "divisor_override"]


@pytest.mark.parametrize("name, expected", [
    ("conv1d", _CONV), ("conv2d", _CONV), ("conv3d", _CONV),
    ("conv_transpose1d", _TRANSPOSE), ("conv_transpose2d", _TRANSPOSE), ("conv_transpose3d", _TRANSPOSE),
    ("sequence_mask", ["self", "lengths", "max_length"]),
    ("topk", ["self", "x", "k", "axis", "largest", "sorted"]),
    ("gather", ["self", "x", "axis", "index"]),
    ("logsumexp", ["self", "x", "axis", "keepdims"]),
    ("cross_entropy", ["self", "logits", "codes", "reduction", "weight", "probabilities"]),
    ("max_pool1d", _MAX), ("max_pool2d", _MAX), ("max_pool3d", _MAX),
    ("avg_pool1d", _AVG[:-1]), ("avg_pool2d", _AVG), ("avg_pool3d", _AVG),
    ("adaptive_avg_pool1d", ["self", "x", "output_size"]),
    ("adaptive_avg_pool2d", ["self", "x", "output_size"]),
    ("adaptive_avg_pool3d", ["self", "x", "output_size"]),
    ("adaptive_max_pool1d", ["self", "x", "output_size", "return_indices"]),
    ("adaptive_max_pool2d", ["self", "x", "output_size", "return_indices"]),
    ("interpolate", ["self", "x", "size", "scale_factor", "mode", "align_corners", "recompute_scale_factor",
                     "antialias"]),
    ("pixel_shuffle", ["self", "x", "upscale_factor"]),
    ("pixel_unshuffle", ["self", "x", "downscale_factor"]),
    ("pad", ["self", "x", "pads", "value", "mode"]),
    ("batch_norm", ["self", "input", "running_mean", "running_var", "weight", "bias", "training", "momentum", "eps"]),
    ("group_norm", ["self", "input", "num_groups", "weight", "bias", "eps"]),
    ("instance_norm", ["self", "input", "running_mean", "running_var", "weight", "bias", "use_input_stats",
                       "momentum", "eps"]),
    ("prelu", ["self", "input", "weight"]),
    ("mish", ["self", "input"]),
    ("multi_head_attention", ["self", "query", "key", "value", "num_heads", "in_proj_weight", "in_proj_bias",
                              "out_proj_weight", "out_proj_bias", "key_lengths", "attn_mask", "is_causal",
                              "dropout_p", "training", "seed", "counter"]),
    ("positional_encoding", ["self", "x", "dropout_p", "training", "seed", "counter"]),
    ("smooth_l1_loss", ["self", "input", "target", "reduction", "beta"]),
    ("nll_loss", ["self", "input", "target", "weight", "ignore_index", "reduction"]),
    ("kl_div", ["self", "input", "target", "reduction", "log_target"]),
    ("binary_cross_entropy_with_logits", ["self", "input", "target", "weight", "reduction", "pos_weight"]),
    ("ctc_loss", ["self", "log_probs", "targets", "input_lengths", "target_lengths", "blank", "reduction",
                  "zero_infinity"]),
    ("selective_scan", ["self", "u", "delta", "A_log", "B", "C", "D"]),
    ("ssd_scan", ["self", "x", "dt", "A_log", "D"]),
    ("trapezoid_scan", ["self", "v", "k", "q", "dt", "A", "trap", "D", "heads"]),
])
def test_parameter_names(name, expected):
    assert list(inspect.signature(getattr(ops.Session, name)).parameters) == expected


def test_pool_defaults_are_torchs():
    p = inspect.signature(ops.Session.avg_pool2d).parameters
    assert (p["stride"].default, p["padding"].default, p["ceil_mode"].default, p["count_include_pad"].default,
            p["divisor_override"].default) == (None, 0, False, True, None)
    p = inspect.signature(ops.Session.max_pool3d).parameters
    assert (p["dilation"].default, p["return_indices"].default) == (1, False)


def _t(s, shape, value=0.1):
    return s.tensor(np.full(shape, value, dtype=np.float32))


# ---------------------------------------------------------------- convolutions

def test_conv_shapes():
    with ops.Session() as s:
        assert s.shape(s.conv1d(_t(s, (2, 4, 7)), _t(s, (4, 2, 3)), _t(s, (4,)), stride=2, padding=2,
                                dilation=2, groups=2)) == (2, 4, 4)
        assert s.shape(s.conv1d(_t(s, (2, 3, 8)), _t(s, (4, 3, 3)), padding="same")) == (2, 4, 8)
        assert s.shape(s.conv1d(_t(s, (2, 3, 8)), _t(s, (4, 3, 3)), padding="valid")) == (2, 4, 6)
        assert s.shape(s.conv2d(_t(s, (1, 2, 5, 6)), _t(s, (3, 2, 2, 3)), stride=(1, 2), padding=(2, 0),
                                dilation=(2, 1))) == (1, 3, 7, 2)
        # a square call and its tuple spelling give the same bytes
        a = s.numpy(s.conv2d(_t(s, (1, 2, 5, 5), 0.25), _t(s, (3, 2, 3, 3)), stride=2, padding=1))
        b = s.numpy(s.conv2d(_t(s, (1, 2, 5, 5), 0.25), _t(s, (3, 2, 3, 3)), stride=(2, 2), padding=(1, 1),
                             dilation=(1, 1)))
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
        assert s.shape(s.conv3d(_t(s, (1, 2, 3, 4, 4)), _t(s, (2, 1, 2, 2, 2)), stride=(1, 2, 1),
                                padding=(1, 0, 1), dilation=(1, 1, 2), groups=2)) == (1, 2, 4, 2, 4)
        assert s.shape(s.conv_transpose1d(_t(s, (1, 2, 4)), _t(s, (2, 3, 3)), _t(s, (3,)), stride=2, padding=1,
                                          output_padding=1)) == (1, 3, 8)
        assert s.shape(s.conv_transpose2d(_t(s, (1, 2, 3, 3)), _t(s, (2, 2, 3, 2)), stride=(2, 1),
                                          padding=(1, 0), output_padding=(1, 0), groups=2,
                                          dilation=(1, 2))) == (1, 4, 6, 5)
        assert s.shape(s.conv_transpose3d(_t(s, (1, 2, 2, 3, 3)), _t(s, (2, 2, 3, 3, 2)), _t(s, (4,)),
                                          stride=(2, 1, 2), padding=(1, 0, 1), output_padding=(1, 0, 1), groups=2,
                                          dilation=(1, 2, 1))) == (1, 4, 4, 7, 5)


def test_conv_refusals_in_words():
    with ops.Session() as s:
        x1, w1 = _t(s, (1, 2, 4)), _t(s, (2, 2, 3))
        with pytest.raises(ValueError, match=r"conv1d: the dilated kernel \(5\) is larger than the padded input \(4\)"):
            s.conv1d(x1, w1, dilation=2)
        with pytest.raises(ValueError, match="conv1d: stride must be an integer or a tuple of 1 integers, got 2"):
            s.conv1d(x1, w1, stride=(1, 1))
        with pytest.raises(ValueError, match="conv1d: padding must be an integer, a tuple of integers, 'valid' or 'same'"):
            s.conv1d(x1, w1, padding="full")
        with pytest.raises(ValueError, match="padding='same' needs stride 1"):
            s.conv1d(x1, w1, padding="same", stride=2)
        with pytest.raises(ValueError, match=r"padding='same' needs dilation \* \(kernel_size - 1\) even"):
            s.conv1d(_t(s, (1, 2, 6)), _t(s, (2, 2, 2)), padding="same")
        with pytest.raises(TypeError, match="stride must be an integer"):
            s.conv1d(x1, w1, stride=1.5)
        with pytest.raises(ValueError, match="dilation must be >= 1"):
            s.conv2d(_t(s, (1, 2, 4, 4)), _t(s, (2, 2, 2, 2)), dilation=0)
        with pytest.raises(ValueError, match=r"with groups \(2\) dividing C \(3\)"):
            s.conv3d(_t(s, (1, 3, 2, 2, 2)), _t(s, (2, 1, 1, 1, 1)), groups=2)
        with pytest.raises(ValueError, match=r"conv3d takes x \(N, C, D, H, W\)"):
            s.conv3d(_t(s, (1, 2, 4, 4)), _t(s, (3, 2, 2, 2)))
        with pytest.raises(ValueError, match=r"the bias needs one value per output channel \(2\)"):
            s.conv1d(x1, w1, _t(s, (3,)))
        with pytest.raises(ValueError, match="output_padding must be smaller than stride"):
            s.conv_transpose1d(x1, w1, stride=2, output_padding=2)
        with pytest.raises(ValueError, match="the weight's first dimension must be x's channels"):
            s.conv_transpose2d(_t(s, (1, 2, 3, 3)), _t(s, (3, 2, 2, 2)))
        with pytest.raises(ValueError, match="output_padding must be smaller than stride"):
            s.conv_transpose3d(_t(s, (1, 2, 2, 2, 2)), _t(s, (2, 2, 2, 2, 2)), stride=2, output_padding=(0, 2, 0))
        with pytest.raises(ValueError, match=r"conv_transpose3d takes x \(N, C, D, H, W\)"):
            s.conv_transpose3d(_t(s, (1, 2, 3, 3)), _t(s, (2, 2, 2, 2)))
        with pytest.raises((TypeError, ValueError), match="must be floating-point tensors"):
            s.conv1d(s.ids(np.zeros((2, 4), dtype=np.int64)), w1)


def _round_trip(s, tmp_path, name, inputs, outputs, arrays):
    expected = [np.asarray(s.numpy(h)) for h in outputs]
    program = s.capture(inputs=inputs, outputs=outputs)
    path = str(tmp_path / name)
    program.save(path, verify=False)
    loaded = s.load_program(path)
    again = loaded.run(*arrays)
    if not isinstance(again, (list, tuple)):
        again = [again]
    assert len(again) == len(expected)
    for got, want in zip(again, expected):
        assert np.asarray(got).tobytes() == want.tobytes()


def test_conv_program_save_load_round_trip(tmp_path):
    x1 = np.linspace(-1, 1, 2 * 4 * 7, dtype=np.float32).reshape(2, 4, 7)
    w1 = np.linspace(-0.5, 0.5, 4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3)
    x2 = np.linspace(-1, 1, 1 * 2 * 3 * 3, dtype=np.float32).reshape(1, 2, 3, 3)
    w2 = np.linspace(-0.5, 0.5, 2 * 2 * 3 * 2, dtype=np.float32).reshape(2, 2, 3, 2)
    with ops.Session() as s:
        h1, hw1, h2, hw2 = s.tensor(x1), s.tensor(w1), s.tensor(x2), s.tensor(w2)
        y1 = s.conv1d(h1, hw1, stride=2, padding=2, dilation=2, groups=2)
        y2 = s.conv_transpose2d(h2, hw2, stride=(2, 1), padding=(1, 0), output_padding=(1, 0), groups=2,
                                dilation=(1, 2))
        y3 = s.conv2d(h2, s.tensor(np.ones((2, 2, 2, 2), np.float32)), padding=(1, 0), dilation=(2, 1))
        _round_trip(s, tmp_path, "convolutions.program", [h1, hw1, h2, hw2], [y1, y2, y3], [x1, w1, x2, w2])


# ---------------------------------------------------------------- extra operations

def test_extra_shapes_and_kinds():
    with ops.Session() as s:
        lens = s.tensor(np.array([2.0, 0.0, 3.0], dtype=np.float32))
        assert np.asarray(s.numpy(s.sequence_mask(lens, 4))).shape == (3, 4)
        x = s.tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
        values, indices = s.topk(x, 2, axis=1)
        assert np.asarray(s.numpy(values)).shape == (2, 2, 4)
        assert np.asarray(s.numpy(indices)).view(np.int32).max() <= 2
        # topk's indices are an integer tensor: gather accepts them
        assert np.asarray(s.numpy(s.gather(x, 1, indices))).tobytes() == np.asarray(s.numpy(values)).tobytes()
        assert np.asarray(s.numpy(s.logsumexp(x, 2))).shape == (2, 3)
        assert np.asarray(s.numpy(s.logsumexp(x, 0, keepdims=True))).shape == (1, 3, 4)
        z = s.tensor(np.zeros((3, 4), dtype=np.float32))
        t = s.tensor(np.full((3, 4), 0.25, dtype=np.float32))
        assert np.asarray(s.numpy(s.cross_entropy(z, t, probabilities=True))).size == 1
        assert np.asarray(s.numpy(s.cross_entropy(z, t, weight=s.tensor(np.ones((3, 1), np.float32)),
                                                  probabilities=True))).size == 1
        # the caller names a distribution; a target of the logits' shape is never guessed to be one
        with pytest.raises(Exception):
            s.cross_entropy(z, t)
        # class codes keep the class-code loss, and are refused as a distribution
        codes = s.tensor(np.array([[0.0], [1.0], [3.0]], dtype=np.float32))
        assert np.asarray(s.numpy(s.cross_entropy(z, codes))).size == 1
        with pytest.raises(ValueError, match="a target distribution must have the logits' shape"):
            s.cross_entropy(z, codes, probabilities=True)


def test_extra_refusals_in_words():
    with ops.Session() as s:
        x = s.tensor(np.ones((2, 3), dtype=np.float32))
        with pytest.raises(ValueError, match=r"topk: k must be in \[1, 3\]"):
            s.topk(x, 4)
        with pytest.raises(TypeError, match="gather: index must be an integer tensor made with Session.ids"):
            s.gather(x, 1, np.zeros((2, 3), dtype=np.int64))
        with pytest.raises(ValueError, match="gather: index must be an integer tensor made with Session.ids"):
            s.gather(x, 1, s.tensor(np.zeros((2, 3), dtype=np.float32)))
        with pytest.raises(ValueError, match=r"gather: index 3 at position 1 is outside \[0, 3\)"):
            s.gather(x, 1, s.ids(np.array([[0, 3], [1, 2]])))
        with pytest.raises(ValueError, match="gather: index must have x's size on every dimension except axis"):
            s.gather(x, 1, s.ids(np.zeros((3, 2), dtype=np.int64)))
        with pytest.raises(ValueError, match="sequence_mask: lengths must be a floating-point tensor"):
            s.sequence_mask(s.ids(np.array([1, 2])), 3)
        with pytest.raises(ValueError, match=r"sequence_mask: max_length must be an integer in \[1, 2\^24\)"):
            s.sequence_mask(s.tensor(np.ones((2, 1), np.float32)), 0)
        with pytest.raises(TypeError, match="logsumexp: axis must be one integer"):
            s.logsumexp(x, (0, 1))
        with pytest.raises(Exception, match="axis 2 is out of range"):
            s.logsumexp(x, 2)


def test_extra_program_save_load_round_trip(tmp_path):
    data = np.array([[1.0, 5.0, 3.0, 5.0], [7.0, -1.0, 7.0, 2.0]], dtype=np.float32)
    lens = np.array([[1.0], [3.0]], dtype=np.float32)
    target = np.array([[0.7, 0.1, 0.1, 0.1], [0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    with ops.Session() as s:
        x, ln, t = s.tensor(data), s.tensor(lens), s.tensor(target)
        values, _ = s.topk(x, 2)
        out = s.add(s.sum(values), s.sum(s.logsumexp(x, 1)))
        out = s.add(out, s.cross_entropy(x, t, weight=s.reshape(s.sum(s.sequence_mask(ln, 4), axis=1), (2, 1)),
                                         probabilities=True))
        _round_trip(s, tmp_path, "extra.program", [x, ln, t], [out], [data, lens, target])


# ---------------------------------------------------------------- pools

def test_pool_shapes_and_admission():
    with ops.Session() as s:
        x1 = s.tensor(np.ones((2, 3, 7), dtype=np.float32))
        x2 = s.tensor(np.ones((1, 2, 5, 6), dtype=np.float32))
        x3 = s.tensor(np.ones((1, 2, 3, 4, 4), dtype=np.float32))

        def shape(h):
            return np.asarray(s.numpy(h)).shape

        assert shape(s.max_pool1d(x1, 2, stride=2, padding=1, dilation=2, ceil_mode=True)) == (2, 3, 4)
        assert shape(s.avg_pool1d(x1, 3, stride=2, padding=1, count_include_pad=False)) == (2, 3, 4)
        assert shape(s.max_pool2d(x2, (3, 2), stride=(2, 1), padding=(1, 1), dilation=(1, 2))) == (1, 2, 3, 6)
        assert shape(s.max_pool2d(x2, 2)) == (1, 2, 2, 3)
        assert shape(s.avg_pool2d(x2, 2, divisor_override=3)) == (1, 2, 2, 3)
        assert shape(s.max_pool3d(x3, 2, stride=(1, 2, 2), padding=(1, 1, 0), ceil_mode=True)) == (1, 2, 4, 3, 2)
        assert shape(s.avg_pool3d(x3, (1, 2, 2))) == (1, 2, 3, 2, 2)
        assert shape(s.adaptive_avg_pool1d(x1, 3)) == (2, 3, 3)
        assert shape(s.adaptive_avg_pool1d(x1, 1)) == (2, 3, 1)
        assert shape(s.adaptive_max_pool1d(x1, 4)) == (2, 3, 4)
        assert shape(s.adaptive_avg_pool2d(x2, (None, 4))) == (1, 2, 5, 4)
        assert shape(s.adaptive_max_pool2d(x2, 1)) == (1, 2, 1, 1)
        assert shape(s.adaptive_avg_pool3d(x3, (None, 2, 1))) == (1, 2, 3, 2, 1)
        ids = s.ids(np.zeros((2, 3, 7), dtype=np.int64))
        with pytest.raises(ValueError, match="max_pool1d: x must be a floating-point tensor"):
            s.max_pool1d(ids, 2)


def test_pool_refusals_in_words():
    with ops.Session() as s:
        x1 = s.tensor(np.ones((1, 1, 7), dtype=np.float32))
        x2 = s.tensor(np.ones((1, 1, 4, 4), dtype=np.float32))
        x3 = s.tensor(np.ones((1, 1, 2, 4, 4), dtype=np.float32))
        with pytest.raises(ValueError, match="return_indices=True is not supported: a Session operation returns "
                                             "one tensor"):
            s.max_pool2d(x2, 2, return_indices=True)
        with pytest.raises(ValueError, match="return_indices=True is not supported"):
            s.adaptive_max_pool1d(x1, 2, return_indices=True)
        with pytest.raises(ValueError, match="kernel_size must be an integer or a tuple of 2 integers, got 3 values"):
            s.max_pool2d(x2, (2, 2, 2))
        with pytest.raises(TypeError, match="kernel_size must be an integer"):
            s.avg_pool1d(x1, 2.5)
        with pytest.raises(ValueError, match="stride must be >= 1"):
            s.max_pool3d(x3, 2, stride=0)
        with pytest.raises(ValueError, match=r"padding must be non-negative and at most half of kernel_size "
                                             r"\(padding 2, kernel_size 3\)"):
            s.max_pool1d(x1, 3, padding=2)
        with pytest.raises(ValueError, match="the window does not fit the padded input"):
            s.avg_pool1d(x1, 9)
        with pytest.raises(ValueError, match="divisor_override must be >= 1"):
            s.avg_pool2d(x2, 2, divisor_override=0)
        with pytest.raises(ValueError, match=r"max_pool1d: x must be \(N, C, L\), got a tensor of 4 dimensions"):
            s.max_pool1d(x2, 2)
        with pytest.raises(ValueError, match=r"avg_pool3d: x must be \(N, C, D, H, W\)"):
            s.avg_pool3d(x2, 2)
        with pytest.raises(ValueError, match="output_size must be >= 1"):
            s.adaptive_avg_pool2d(x2, 0)
        with pytest.raises(ValueError, match="output_size must be an integer or a tuple of 3 integers or None"):
            s.adaptive_avg_pool3d(x3, (1, 1))
        # every positive output size: PyTorch's general windows, the mean of ones is one
        y = np.asarray(s.numpy(s.adaptive_avg_pool3d(x3, (1, 3, 3))))
        assert y.shape == (1, 1, 1, 3, 3)
        assert y.reshape(-1).tolist() == [1.0] * 9


def test_pool_program_save_load_round_trip(tmp_path):
    a = (np.arange(42, dtype=np.float32).reshape(2, 3, 7) * np.float32(0.25)) - np.float32(4.0)
    b = np.arange(70, dtype=np.float32).reshape(1, 2, 5, 7) * np.float32(-0.125)
    with ops.Session() as s:
        x = s.tensor(a)
        y = s.tensor(b)
        out = [s.max_pool1d(x, 2, padding=1, dilation=2, ceil_mode=True),
               s.avg_pool2d(y, 3, stride=2, padding=1, count_include_pad=False),
               s.max_pool2d(y, 2),
               s.adaptive_avg_pool1d(x, 3),
               s.adaptive_max_pool2d(y, (None, 3))]
        _round_trip(s, tmp_path, "pools.program", [x, y], out, [a, b])


def test_pool_in_a_scan_cell_and_a_custom_operation():
    xs = np.arange(4 * 2 * 7, dtype=np.float32).reshape(4, 1, 2, 7) * np.float32(0.5)
    with ops.Session() as c:
        state = c.tensor(np.zeros((1, 2, 3), dtype=np.float32))
        x_t = c.tensor(xs[0])
        pooled = c.adaptive_avg_pool1d(x_t, 3)
        cell = c.capture(inputs=[state, x_t], outputs=[c.add(state, pooled), pooled])
        with ops.Session() as s:
            ys, final = s.scan(cell, s.tensor(xs), s.tensor(np.zeros((1, 2, 3), dtype=np.float32)))
            direct = [np.asarray(s.numpy(s.adaptive_avg_pool1d(s.tensor(xs[t]), 3))) for t in range(4)]
            assert np.asarray(s.numpy(ys)).tobytes() == np.stack(direct).tobytes()
    x0 = np.arange(14, dtype=np.float32).reshape(1, 2, 7)
    with ops.Session() as f, ops.Session() as g:
        fx = f.tensor(x0)
        forward = f.capture(inputs=[fx], outputs=[f.max_pool1d(fx, 2, ceil_mode=True)])
        gy = g.tensor(np.zeros((1, 2, 4), dtype=np.float32))
        backward = g.capture(inputs=[gy], outputs=[g.pad(gy, (0, 0, 0, 0, 0, 3))])
        with ops.Session(record=True) as s:
            op = s.custom_op(forward, backward)
            x = s.tensor(x0, requires_grad=True)
            y = s.custom(op, x)
            assert np.asarray(s.numpy(y)).reshape(-1).tolist() == [1.0, 3.0, 5.0, 6.0, 8.0, 10.0, 12.0, 13.0]


# ---------------------------------------------------------------- resizes and pad

def test_resize_shapes():
    with ops.Session() as s:
        x = s.tensor(np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4))
        z = s.tensor(np.arange(10, dtype=np.float32).reshape(1, 2, 5))

        def shape(h):
            return np.asarray(s.numpy(h)).shape

        assert shape(s.interpolate(x, scale_factor=2)) == (1, 2, 6, 8)
        assert shape(s.interpolate(x, scale_factor=(2, 1.5), mode="bilinear")) == (1, 2, 6, 6)
        assert shape(s.interpolate(x, size=5, mode="bilinear", align_corners=True)) == (1, 2, 5, 5)
        assert shape(s.interpolate(z, size=(7,), mode="linear")) == (1, 2, 7)
        assert shape(s.pixel_shuffle(s.tensor(np.ones((1, 8, 2, 3), np.float32)), 2)) == (1, 2, 4, 6)
        assert shape(s.pixel_unshuffle(x, 1)) == (1, 2, 3, 4)
        assert shape(s.pad(x, [0, 0, 1, 2, 0, 0, 2, 1], mode="reflect")) == (1, 2, 6, 7)
        assert shape(s.pad(z, [0, 0, 3, 0, 0, 9], mode="replicate")) == (1, 2, 17)


def test_pad_constant_unchanged():
    # the positional value (ONNX pads over any axes) and mode='constant' give the same bytes, and the old test's
    # padded matrix: one leading row and two trailing columns of -1.5 around [[0, 1, 2], [3, 4, 5]]
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    with ops.Session() as s:
        x = s.tensor(data)
        a = np.asarray(s.numpy(s.pad(x, [1, 0, 0, 2], -1.5)))
        b = np.asarray(s.numpy(s.pad(x, [1, 0, 0, 2], value=-1.5, mode="constant")))
    assert a.tobytes() == b.tobytes()
    assert a.shape == (3, 5)
    assert a.reshape(-1).tolist() == [-1.5, -1.5, -1.5, -1.5, -1.5,
                                      0.0, 1.0, 2.0, -1.5, -1.5,
                                      3.0, 4.0, 5.0, -1.5, -1.5]


def test_resize_refusals_in_words():
    with ops.Session() as s:
        x = s.tensor(np.ones((1, 2, 2, 3), dtype=np.float32))
        z = s.tensor(np.ones((1, 2, 3), dtype=np.float32))
        v = s.tensor(np.ones((1, 1, 2, 2, 2), dtype=np.float32))
        with pytest.raises(ValueError, match="give exactly one of size or scale_factor"):
            s.interpolate(x)
        with pytest.raises(ValueError, match="give exactly one of size or scale_factor"):
            s.interpolate(x, size=4, scale_factor=2)
        with pytest.raises(ValueError, match="mode 'bicubic' is not available"):
            s.interpolate(x, scale_factor=2, mode="bicubic")
        with pytest.raises(ValueError, match="mode 'trilinear' is not available"):
            s.interpolate(v, scale_factor=2, mode="trilinear")
        with pytest.raises(ValueError, match="unknown mode 'cubic'"):
            s.interpolate(x, scale_factor=2, mode="cubic")
        with pytest.raises(ValueError, match="align_corners can only be set with mode 'linear' or 'bilinear'"):
            s.interpolate(x, scale_factor=2, align_corners=False)
        with pytest.raises(ValueError, match="antialias=True is not available"):
            s.interpolate(x, scale_factor=0.5, mode="bilinear", antialias=True)
        with pytest.raises(ValueError, match="recompute_scale_factor needs scale_factor, not size"):
            s.interpolate(x, size=4, recompute_scale_factor=True)
        with pytest.raises(ValueError, match="scale_factor must be positive"):
            s.interpolate(x, scale_factor=-2)
        with pytest.raises(ValueError, match=r"mode 'linear' needs a 3-D input \(N, C, L\)"):
            s.interpolate(x, scale_factor=2, mode="linear")
        with pytest.raises(ValueError, match=r"mode 'bilinear' needs a 4-D input \(N, C, H, W\)"):
            s.interpolate(z, scale_factor=2, mode="bilinear")
        with pytest.raises(ValueError, match="5-D inputs and mode 'trilinear' have no kernel"):
            s.interpolate(v, scale_factor=2)
        with pytest.raises(ValueError, match="size must have 2 values for a 4-D input, got 1"):
            s.interpolate(x, size=(4,))
        with pytest.raises(ValueError, match="must be divisible by upscale_factor squared"):
            s.pixel_shuffle(x, 2)
        with pytest.raises(ValueError, match="must be divisible by downscale_factor"):
            s.pixel_unshuffle(x, 2)
        with pytest.raises(ValueError, match=r"x must be \(N, C, H, W\)"):
            s.pixel_shuffle(z, 1)
        with pytest.raises(ValueError, match="mode 'circular' is not available"):
            s.pad(z, [0, 0, 1, 0, 0, 1], mode="circular")
        with pytest.raises(ValueError, match="unknown mode 'edge'"):
            s.pad(z, [0, 0, 1, 0, 0, 1], mode="edge")
        with pytest.raises(ValueError, match="mode 'reflect' takes no value"):
            s.pad(z, [0, 0, 1, 0, 0, 1], 2.0, mode="reflect")
        with pytest.raises(ValueError, match="must be smaller than the axis it pads"):
            s.pad(z, [0, 0, 3, 0, 0, 0], mode="reflect")
        with pytest.raises(ValueError, match="the batch and channel counts must be 0"):
            s.pad(z, [0, 1, 0, 0, 0, 0], mode="replicate")
        with pytest.raises(ValueError, match="takes non-negative counts"):
            s.pad(z, [0, 0, -1, 0, 0, 0], mode="replicate")
        with pytest.raises(ValueError, match="5-D reflection and replication have no kernel"):
            s.pad(v, [0] * 10, mode="reflect")
        with pytest.raises(TypeError, match="mode must be a string"):
            s.pad(z, [0, 0, 1, 0, 0, 1], mode=1)


def test_resize_program_save_load_round_trip(tmp_path):
    data = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4) / np.float32(8)
    with ops.Session() as s:
        x = s.tensor(data)
        y = s.pad(s.interpolate(x, scale_factor=1.5, mode="bilinear"), [0, 0, 1, 2, 0, 0, 1, 0], mode="reflect")
        out = s.pixel_shuffle(s.pixel_unshuffle(y, 2), 2)
        _round_trip(s, tmp_path, "resize.program", [x], [out], [data])


def test_create_graph_through_a_layer_op_is_a_value_or_a_refusal():
    """A backward with create_graph=True over a graph holding a layer node (pixel_shuffle) gives the first derivative
    (ones: the sum of a rearrangement) or refuses in words; never another value."""
    with ops.Session(record=True) as s:
        x = s.tensor(np.arange(16, dtype=np.float32).reshape(1, 4, 2, 2), requires_grad=True)
        loss = s.sum(s.pixel_shuffle(x, 2))
        try:
            s.backward(loss, create_graph=True)
        except (ValueError, TypeError, RuntimeError, NotImplementedError) as refusal:
            assert str(refusal)
            return
        assert np.asarray(s.numpy(s.grad_tensor(x))).reshape(-1).tolist() == [1.0] * 16


# ---------------------------------------------------------------- Sequential's layers as operations

def _rest_inputs(shape, salt):
    """A deterministic input of `shape` (layout only)."""
    n = int(np.prod(shape))
    return ((np.arange(n, dtype=np.float32) * np.float32(0.37 + salt)) % np.float32(2.0) - np.float32(1.0)).reshape(
        shape)


def test_rest_shapes():
    with ops.Session() as s:
        x = s.tensor(_rest_inputs((2, 4, 3), 0.0))
        w, b = s.tensor(np.ones(4, np.float32)), s.tensor(np.zeros(4, np.float32))
        rm, rv = s.state(np.zeros(4, np.float32)), s.state(np.ones(4, np.float32))
        assert s.shape(s.batch_norm(x, rm, rv, w, b, training=True)) == (2, 4, 3)
        assert s.shape(s.batch_norm(x, rm, rv, w, b)) == (2, 4, 3)
        assert s.shape(s.group_norm(x, 2, w, b)) == (2, 4, 3)
        assert s.shape(s.instance_norm(x)) == (2, 4, 3)
        assert s.shape(s.prelu(x, w)) == (2, 4, 3)
        assert s.shape(s.mish(x)) == (2, 4, 3)
        q = s.tensor(_rest_inputs((2, 5, 4), 0.1))
        w_in, w_out = s.tensor(np.zeros((4, 12), np.float32)), s.tensor(np.zeros((4, 4), np.float32))
        assert s.shape(s.multi_head_attention(q, q, q, 2, w_in, None, w_out, None)) == (2, 5, 4)
        assert s.shape(s.positional_encoding(q)) == (2, 5, 4)
        p, t = s.tensor(np.zeros((3, 4), np.float32)), s.tensor(np.ones((3, 4), np.float32))
        for loss in (s.smooth_l1_loss(p, t), s.kl_div(p, t), s.binary_cross_entropy_with_logits(p, t, pos_weight=2.0),
                     s.nll_loss(p, s.ids(np.array([0, 3, 1])))):  # driver-loop: over four losses
            assert np.asarray(s.numpy(loss)).size == 1


def test_rest_refusals_in_words():
    with ops.Session() as s:
        x = s.tensor(np.ones((2, 4, 3), np.float32))
        w = s.tensor(np.ones(4, np.float32))
        m, v = s.tensor(np.zeros(4, np.float32)), s.tensor(np.ones(4, np.float32))
        with pytest.raises(ValueError, match="weight and bias must be given together"):
            s.batch_norm(x, m, v, w, None)
        with pytest.raises(ValueError, match="running_mean and running_var must be given together"):
            s.batch_norm(x, m, None, training=True)
        with pytest.raises(ValueError, match="training=False normalizes with running_mean and running_var"):
            s.batch_norm(x, None, None)
        with pytest.raises(ValueError, match="make them with Session.state"):
            s.batch_norm(x, m, v, training=True)
        with pytest.raises(ValueError, match="momentum=None"):
            s.batch_norm(x, m, v, momentum=None)
        with pytest.raises(ValueError, match="num_groups"):
            s.group_norm(x, 3)
        with pytest.raises(ValueError, match="one per channel"):
            s.prelu(x, s.tensor(np.ones(3, np.float32)))
        q = s.tensor(np.ones((1, 3, 4), np.float32))
        k = s.tensor(np.ones((1, 2, 4), np.float32))
        w_in, w_out = s.tensor(np.zeros((4, 12), np.float32)), s.tensor(np.zeros((4, 4), np.float32))
        with pytest.raises(ValueError, match="key and value must be the same tensor"):
            s.multi_head_attention(q, k, q, 2, w_in, None, w_out, None)
        with pytest.raises(ValueError, match="attn_mask is not supported"):
            s.multi_head_attention(q, q, q, 2, w_in, None, w_out, None, attn_mask=q)
        with pytest.raises(TypeError, match="cross-attention .* takes in_proj_weight"):
            s.multi_head_attention(q, k, k, 2, w_in, None, w_out, None)
        with pytest.raises(ValueError, match="num_heads"):
            s.multi_head_attention(q, q, q, 3, w_in, None, w_out, None)
        with pytest.raises(ValueError, match="d_model must be even"):
            s.positional_encoding(s.tensor(np.ones((1, 2, 3), np.float32)))
        p, t = s.tensor(np.zeros((3, 4), np.float32)), s.tensor(np.ones((3, 4), np.float32))
        with pytest.raises(ValueError, match="reduction='none' is not supported"):
            s.smooth_l1_loss(p, t, reduction="none")
        with pytest.raises(ValueError, match="log_target=True is not supported"):
            s.kl_div(p, t, log_target=True)
        with pytest.raises(TypeError, match="pos_weight must be a float"):
            s.binary_cross_entropy_with_logits(p, t, pos_weight=t)
        with pytest.raises(ValueError, match="nll_loss: weight"):
            s.nll_loss(p, s.ids(np.array([0, 1, 2])), weight=t)
        with pytest.raises(ValueError, match="ignore_index is not supported"):
            s.nll_loss(p, s.ids(np.array([0, 1, 2])), ignore_index=0)
        with pytest.raises(ValueError, match=r"target class 4 at position 1 is outside \[0, 4\)"):
            s.nll_loss(p, s.ids(np.array([0, 4, 2])))
        with pytest.raises(ValueError, match="target must be class ids made with Session.ids"):
            s.nll_loss(p, t)
        lp = s.tensor(np.full((4, 2, 3), -1.0986123, np.float32))
        tg = s.ids(np.array([[1, 2], [0, 0]]))
        with pytest.raises(ValueError, match="must not hold the blank index"):
            s.ctc_loss(lp, tg, s.ids(np.array([4, 4])), s.ids(np.array([2, 1])))
        with pytest.raises(ValueError, match="input_lengths must be whole numbers from 0 to the 4 steps"):
            s.ctc_loss(lp, s.ids(np.array([[1, 2], [2, 1]])), s.ids(np.array([5, 4])), s.ids(np.array([2, 1])))
        with pytest.raises(ValueError, match=r"target_lengths must be whole numbers from 0 to the targets' width \(2\)"):
            s.ctc_loss(lp, s.ids(np.array([[1, 2], [2, 1]])), s.ids(np.array([4, 4])), s.ids(np.array([3, 1])))
        with pytest.raises(ValueError, match=r"targets must be class indices in \[0, 3\); sample 1 label 0"):
            s.ctc_loss(lp, s.ids(np.array([[1, 2], [3, 1]])), s.ids(np.array([4, 4])), s.ids(np.array([2, 1])))
        # a blank past a sample's target length is padding and is never read
        padded = s.ctc_loss(lp, s.ids(np.array([[1, 2], [2, 0]])), s.ids(np.array([4, 4])), s.ids(np.array([2, 1])))
        assert np.isfinite(np.asarray(s.numpy(padded))).all()


def test_rest_program_save_load_round_trip(tmp_path):
    x0 = _rest_inputs((2, 4, 2), 0.2)
    with ops.Session() as s:
        x = s.tensor(x0)
        w, b = s.tensor(np.full(4, 1.5, np.float32)), s.tensor(np.full(4, 0.25, np.float32))
        rm, rv = s.tensor(np.zeros(4, np.float32)), s.tensor(np.ones(4, np.float32))
        y = s.add(s.batch_norm(x, rm, rv, w, b), s.mish(s.group_norm(x, 2, w, b)))
        y = s.positional_encoding(s.prelu(y, w))
        _round_trip(s, tmp_path, "layers.program", [x], [y], [x0])
