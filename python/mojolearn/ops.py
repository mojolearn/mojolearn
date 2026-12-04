# SPDX-License-Identifier: Apache-2.0
"""Numerical operations to compose your own algorithms on the GPU.

A :class:`Session` holds tensors on the device and runs one native operation
per call: matrix and batched products, elementwise math with broadcasting,
reductions over any axes, reshapes and axis permutations, concatenation and
splitting, softmax, dense and layer-norm layers, 2-D convolution and
pooling, dropout, row permutations and gathers, losses and metrics.
Chain them to build an inference or hybrid algorithm (a mixture of experts,
an ensemble with learned routing, statistics combined with a learned
representation) without writing a kernel.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.
Every operation here is the one Mojolearn's own trainers run, so a
composition gives the same output bits on every vendor for the same inputs.

Tensors are float32 arrays of up to 8 dimensions addressed by integer
handles; a scalar is a ``(1, 1)`` tensor and a 1-D input becomes one column.
Operations on a matrix keep the shapes they always had: ``sum(x, axis=0)``
of an ``(n, k)`` matrix is ``(1, k)``. Values stay on the
device until you read them back with :meth:`Session.numpy` or
:meth:`Session.scalar`. A read-back is a host step: use :meth:`Session.scalar`
when your Python code must branch on a computed value, and keep everything
else on the device.

With ``Session(record=True)`` the same composition is differentiable: create
the trainable inputs with ``requires_grad=True``, compute a scalar loss, call
:meth:`Session.backward` and read each gradient with :meth:`Session.grad`.
To train, make an optimizer with :meth:`Session.optimizer` and call
:meth:`Session.step` after each backward: the parameters are updated in
place on the device, with the optimizer's state kept there too, so a
training loop reads nothing back unless you ask for it.

``backward(loss, create_graph=True)`` records the gradient computation too,
so each gradient is a tensor (:meth:`Session.grad_tensor`) that you can
differentiate again: second derivatives, Hessian-vector products
(:meth:`Session.hvp`), Jacobian-vector products (:meth:`Session.jvp`) and
vector-Jacobian products (:meth:`Session.vjp`).

:meth:`Session.capture` turns the operations of an inference session into a
:class:`Program`: :meth:`Program.run` runs the whole model on new inputs in
one call, with the same output bits as the operations called one by one, and
:meth:`Program.save` writes it for :meth:`Session.load_program` on any
install.

Example
-------
>>> import numpy as np
>>> from mojolearn import ops
>>> rng = np.random.default_rng(0)
>>> with ops.Session() as s:
...     x = s.tensor(rng.standard_normal((8, 4), dtype=np.float32))
...     w = s.tensor(rng.standard_normal((4, 3), dtype=np.float32))
...     p = s.softmax(s.matmul(x, w))
...     probs = s.numpy(p)
"""
from types import SimpleNamespace as _SimpleNamespace

from ._optional_numpy import require_numpy as _require_numpy
_require_numpy('mojolearn.ops')

from . import _backend
from ._distributed_program import DistributedProgram as _DistributedProgram
from ._partitioned_program import PartitionedProgram as _PartitionedProgram
# A developer testing tool for custom_op backward rules (python/mojolearn/_gradcheck.py).
from ._gradcheck import gradcheck, GradcheckError

__all__ = ["Session", "Program", "BatchSource", "gradcheck", "GradcheckError"]

# autograd/ops_api.mojo OPS_*
_OP = {
    "matmul": 1, "add": 2, "sub": 3, "mul": 4, "div": 5, "relu": 6, "sigmoid": 7,
    "tanh": 8, "exp": 9, "log": 10, "sqrt": 11, "scale": 12, "transpose": 13,
    "reshape": 14, "sum": 15, "mean": 16, "softmax": 17, "log_softmax": 18,
    "linear": 19, "layer_norm": 20, "dropout": 21, "gather_rows": 22,
    "permutation": 23, "mse": 24, "mae": 25, "huber": 26, "bce_with_logits": 27,
    "cross_entropy": 28, "detach": 29, "full": 30, "copy": 31,
    "embedding": 32,
    "reshape_n": 33, "permute": 34, "sum_n": 35, "mean_n": 36, "max": 37, "matmul_n": 38,
    "concat": 39, "narrow": 40, "take": 41, "softmax_n": 42, "log_softmax_n": 43,
    "conv2d": 44, "max_pool2d": 45, "avg_pool2d": 46,
    "erf": 48, "gelu": 49, "softplus": 50, "silu": 51, "leaky_relu": 52, "elu": 53,
    "hard_sigmoid": 54, "hard_swish": 55, "clip": 56, "abs": 57, "floor": 58, "ceil": 59,
    "round": 60, "sin": 61, "cos": 62, "sign": 63, "reciprocal": 64, "pow": 65,
    "minimum": 66, "maximum": 67, "where": 68, "compare": 69, "logical": 70,
    "expand": 71, "argmax": 72, "pad": 73, "any_all": 74, "cumsum": 75, "index": 76,
    # nn-blocks-scatter begin
    "scatter_add": 113, "segment_sum": 114, "segment_mean": 115, "segment_max": 116,
    # nn-blocks-scatter end
    # nn-blocks-qkv begin
    "attention": 122,
    # nn-blocks-qkv end
    # session-ops-resize begin: "pad" with mode 'reflect' / 'replicate' records 153
    "interpolate": 150, "pixel_shuffle": 151, "pixel_unshuffle": 152,
    # session-ops-resize end
    # session-ops-conv begin
    "conv1d": 130, "conv2d_dilated": 131, "conv3d": 132, "conv_transpose1d": 133, "conv_transpose2d": 134,
    "conv_transpose3d": 135,  # lane conv3d-direct-1
    # session-ops-conv end
    # session-ops-pool begin: the base codes (max_pool2d / avg_pool2d with an option record 142 / 143)
    "max_pool1d": 140, "avg_pool1d": 141, "max_pool3d": 144, "avg_pool3d": 145, "adaptive_avg_pool3d": 146,
    "adaptive_avg_pool1d": 147, "adaptive_avg_pool2d": 147, "adaptive_max_pool1d": 148, "adaptive_max_pool2d": 148,
    # session-ops-pool end
    # session-ops-extra begin
    "sequence_mask": 180, "topk": 181, "gather": 182, "logsumexp": 183,
    "flip": 189,  # nn-3d-infer
    # session-ops-extra end
    # session-ops-rest begin
    "batch_norm": 160, "group_norm": 161, "instance_norm": 162, "prelu": 163, "mish": 164,
    "multi_head_attention": 165, "positional_encoding": 166, "smooth_l1_loss": 167, "nll_loss": 168,
    "kl_div": 169, "binary_cross_entropy_with_logits": 170, "ctc_loss": 171, "selective_scan": 172,
    "ssd_scan": 173, "trapezoid_scan": 174,
    # session-ops-rest end
    # scvi-1 begin
    "lgamma": 240, "digamma": 241, "randn_like": 242, "nb_log_prob": 243, "zinb_log_prob": 244,
    "poisson_log_prob": 245,
    # scvi-1 end
    # scvi-2 begin
    "gamma_sample": 246, "poisson_sample": 247,
    # scvi-2 end
    # gnn-edge-1 begin
    "nn_conv": 300, "dmpnn": 301, "mesh_block": 302,
    # gnn-edge-1 end
    # onnx-ops-4 begin
    "scatter_nd": 117, "non_max_suppression": 250, "non_max_suppression_count": 251,
    # onnx-ops-4 end
    # fft-2 begin
    "fft": 260, "ifft": 261, "rfft": 262, "irfft": 263, "afno2d": 264,
    # fft-2 end
}
_GELU = {"none": 0, "tanh": 1}
# the state buffers autograd/ops_api.mojo optimizer_state returns, by kind
_STATE_NAMES = {"sgd": ("momentum_buffer", None, None), "adam": ("exp_avg", "exp_avg_sq", None),
                "adamw": ("exp_avg", "exp_avg_sq", None)}
# autograd/ops_api.mojo OPS_PACK_*: the packed argument block of one call
_PACK_H, _PACK_I, _PACK_F = 3, 7, 15
_PACK_HANDLES, _PACK_INTS, _PACK_FLOATS = 4, 8, 4


# The Python `_int`, `_seed_words`, `_axes`, `Session._sid` and
# `Session._handles` refusals had no caller left (lane py-tail, 2026-11-15):
# every Session operation is one `_SESSION_CALL` and the ops door refuses its
# arguments (providers/python/autograd_ops_frontend_pyapi_door.mojo `_int`,
# `_axes`, `_seed_words`).


class Session:
    """Device tensors and the native operations that combine them.

    Parameters
    ----------
    record : bool, default False
        Record each operation so :meth:`backward` can differentiate the
        composition. Values are the same bits either way.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode. None uses the library default.

    Every operation takes tensor handles and returns the integer handle of a
    new tensor; nothing is copied back to the host until you call
    :meth:`numpy`, :meth:`scalar` or :meth:`grad`. The metrics
    (:meth:`accuracy`, :meth:`log_loss`, :meth:`roc_auc`) return a float.

    A session is a context manager; :meth:`close` (or leaving the ``with``
    block) returns its device memory.

    Examples
    --------
    Compose an inference step and read a scalar back:

    >>> import numpy as np
    >>> from mojolearn import ops
    >>> rng = np.random.default_rng(0)
    >>> with ops.Session() as s:
    ...     x = s.tensor(rng.standard_normal((32, 4), dtype=np.float32))
    ...     w = s.tensor(rng.standard_normal((4, 2), dtype=np.float32))
    ...     h = s.linear(x, w, activation="tanh")
    ...     total = s.scalar(s.sum(h))

    Train a linear model with Adam, the parameters staying on the device:

    >>> X = rng.standard_normal((64, 4), dtype=np.float32)
    >>> Y = rng.standard_normal((64, 1), dtype=np.float32)
    >>> with ops.Session(record=True) as s:
    ...     w = s.tensor(np.zeros((4, 1), dtype=np.float32), requires_grad=True)
    ...     b = s.tensor(np.zeros((1, 1), dtype=np.float32), requires_grad=True)
    ...     x, y = s.tensor(X), s.tensor(Y)
    ...     opt = s.optimizer("adam", lr=0.01)
    ...     for epoch in range(20):
    ...         s.backward(s.mse(s.linear(x, w, b), y))
    ...         s.step(opt, [w, b])
    ...         s.reset()
    ...     weights = s.numpy(w)

    Record the same composition and differentiate a loss:

    >>> y = rng.standard_normal((32, 2), dtype=np.float32)
    >>> with ops.Session(record=True) as s:
    ...     x = s.tensor(rng.standard_normal((32, 4), dtype=np.float32))
    ...     w = s.tensor(rng.standard_normal((4, 2), dtype=np.float32), requires_grad=True)
    ...     loss = s.mse(s.matmul(x, w), s.tensor(y))
    ...     s.backward(loss)
    ...     grad_w = s.grad(w)

    Train a score at every step of sequences of different lengths: an
    embedding of each sequence's category beside its per-step features, a
    GRU over every step, a linear head on every step's state and a binary
    loss at every step, the padded steps masked out and the positive steps
    weighted 30 times (``x`` is time first):

    >>> T, B, F, E, H = 12, 4, 3, 2, 8
    >>> X = rng.standard_normal((T, B, F), dtype=np.float32)
    >>> lengths = np.array([12, 9, 5, 7], dtype=np.float32)
    >>> category = np.array([0, 2, 1, 2])
    >>> Y = (rng.random((T, B, 1)) < 0.2).astype(np.float32)
    >>> valid = (np.arange(T)[:, None] < lengths[None, :]).astype(np.float32)[:, :, None]
    >>> W = (valid * np.where(Y > 0, 30.0, 1.0)).astype(np.float32)
    >>> def init(*shape):
    ...     return rng.uniform(-0.3, 0.3, shape).astype(np.float32)
    >>> with ops.Session(record=True) as s:
    ...     table = s.tensor(init(3, E), requires_grad=True)
    ...     w_ih = s.tensor(init(3 * H, F + E), requires_grad=True)
    ...     w_hh = s.tensor(init(3 * H, H), requires_grad=True)
    ...     b_ih = s.tensor(init(1, 3 * H), requires_grad=True)
    ...     b_hh = s.tensor(init(1, 3 * H), requires_grad=True)
    ...     w_out = s.tensor(init(H, 1), requires_grad=True)
    ...     b_out = s.tensor(init(1, 1), requires_grad=True)
    ...     params = [table, w_ih, w_hh, b_ih, b_hh, w_out, b_out]
    ...     x, y, w, n = s.tensor(X), s.tensor(Y), s.tensor(W), s.tensor(lengths)
    ...     opt = s.optimizer("adam", lr=0.01)
    ...     for epoch in range(5):
    ...         e = s.expand(s.reshape(s.embedding(table, category), (1, B, E)), (T, B, E))
    ...         h = s.gru(s.concat([x, e], axis=2), w_ih, w_hh, b_ih, b_hh, lengths=n)
    ...         logits = s.linear(h, w_out, b_out)
    ...         s.backward(s.bce_with_logits(logits, y, weight=w))
    ...         s.step(opt, params)
    ...         s.reset()
    ...     head = s.numpy(w_out)
    """

    def __init__(self, record=False, numeric_mode=None, device=None):
        return _SESSION_INITIALIZE(self, record, numeric_mode, _SESSION_CONNECTIONS, device, Program)

    # ------------------------------------------------------------ lifetime
    def close(self):
        """Free every tensor of the session and its device memory."""
        return _SESSION_CALL(self, "close", ())

    def __enter__(self):
        return _SESSION_CALL(self, "enter", ())

    def __exit__(self, *exc):
        return _SESSION_CALL(self, "exit", ())

    def reset(self):
        """Drop every computed tensor (and the recorded graph); tensors made
        with :meth:`tensor` stay valid. Call it between independent passes to
        reuse their memory."""
        return _SESSION_CALL(self, "reset", ())

    def free(self, h):
        """Release tensor ``h``; its memory is reused after :meth:`reset`."""
        return _SESSION_CALL(self, "free", (h,))

    def gradient_report(self, handles, *, values=True):
        """Explain gradient availability and report nonfinite or zero values for tensors."""
        return _SESSION_CALL(self, "gradient_report", (handles, values))

    def execution_profile_begin(self):
        """Begin executor allocation, transfer, synchronization and operation accounting."""
        return _SESSION_CALL(self, "execution_profile_begin", ())

    def execution_profile_end(self):
        """Drain the executor and return counters for the active profiling interval."""
        return _SESSION_CALL(self, "execution_profile_end", ())

    def profile_reset(self):
        """Clear the process-wide launch profile (recorded when the
        MOJOLEARN_AG_PROFILE environment variable is set)."""
        return _SESSION_CALL(self, "profile_reset", ())

    def profile_report(self):
        """The process-wide launch profile as text: launches per operation."""
        return _SESSION_CALL(self, "profile_report", ())

    # ------------------------------------------------------------ data
    def tensor(self, x, requires_grad=False):
        """Copy an array to the device; returns its handle.

        ``x`` is a scalar or an array of up to 8 dimensions of bool,
        integers, float16, float32 or float64, used as float32. A scalar is
        a ``(1, 1)`` tensor and a 1-D array one column; a 2-D array may have
        any memory layout; an array of 3 or more dimensions keeps its shape
        and must be C-contiguous (pass ``numpy.ascontiguousarray(x)``).
        ``requires_grad=True`` (recording sessions only) makes it a
        trainable input whose gradient :meth:`grad` returns after
        :meth:`backward`.
        """
        return _SESSION_CALL(self, "tensor", (x, requires_grad))

    def ids(self, x):
        """Copy an array of integer ids to the device; returns its handle.

        ``x`` is an array of up to 8 dimensions of any integer dtype, held
        as int32 values. Pass the handle as the ``ids`` of
        :meth:`embedding` or the ``indices`` of :meth:`take`: the result is
        the same as passing the array itself, and :meth:`capture` can then
        name the ids as an input of a :class:`Program`, so a language model
        captured once runs on new token ids. The tensor takes no gradient;
        read its values with ``s.numpy(h).view(numpy.int32)``.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> rng = np.random.default_rng(0)
        >>> with ops.Session() as s:
        ...     table = s.tensor(rng.standard_normal((10, 4), dtype=np.float32))
        ...     tokens = s.ids(np.array([[3, 1, 4], [1, 5, 9]]))
        ...     h = s.embedding(table, tokens)
        ...     model = s.capture(inputs=[tokens], outputs=[h])
        ...     rows = model.run(np.array([[2, 7, 1], [8, 2, 8]]))
        """
        return _SESSION_CALL(self, "ids", (x,))

    def state(self, x, ids=False):
        """Copy an array to the device as carried state; returns its handle.

        A state tensor is carried from one call to the next and
        :meth:`Session.capture` records it as state of the program, so
        :meth:`Program.decode` and :meth:`Program.while_loop` advance it
        without copies. An operation that keeps state between calls
        writes its state tensors in place. ``x`` is accepted as in
        :meth:`tensor`, or as in :meth:`ids` with ``ids=True`` (integer
        state such as a position). A state tensor takes no gradient.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     position = s.state(np.zeros((1, 1), np.int32), ids=True)
        """
        return _SESSION_CALL(self, "state", (x, ids))

    def shape(self, h):
        """The shape of tensor ``h`` as a tuple: ``(rows, cols)`` for a
        matrix, every dimension for a tensor of another rank."""
        return _SESSION_CALL(self, "shape", (h,))

    def numpy(self, h):
        """Tensor ``h``'s values as a new float32 array of its shape."""
        return _SESSION_CALL(self, "numpy", (h,))

    def scalar(self, h):
        """The value of a ``(1, 1)`` tensor as a Python float, for branching
        in your code on a computed value."""
        return _SESSION_CALL(self, "scalar", (h,))

    def full(self, shape, value):
        """A new tensor of ``shape`` (up to 8 dimensions) with every
        element ``value``."""
        return _SESSION_CALL(self, "full", (shape, value))

    def copy(self, x):
        """A copy of ``x`` that carries no gradient."""
        return _SESSION_CALL(self, "copy", (x,))

    def detach(self, x):
        """``x`` as a constant: later operations pass no gradient back to it."""
        return _SESSION_CALL(self, "detach", (x,))

    # ------------------------------------------------------------ the call
    # ------------------------------------------------------------ elementwise and products
    def matmul(self, a, b):
        """The matrix product of the last two axes, ``a @ b``.

        Leading axes are batch axes and broadcast as in NumPy: a
        ``(batch, heads, m, k)`` tensor times a ``(batch, heads, k, n)`` or
        a ``(k, n)`` tensor gives ``(batch, heads, m, n)``.
        """
        return _SESSION_CALL(self, "matmul", (a, b))

    def add(self, a, b):
        """``a + b`` with NumPy broadcasting: shapes are aligned on the
        right and an axis of length 1 stretches. For matrices, a ``(1, 1)``,
        ``(1, cols)`` or ``(rows, 1)`` operand broadcasts."""
        return _SESSION_CALL(self, "add", (a, b))

    def sub(self, a, b):
        """``a - b`` with the broadcasting of :meth:`add`."""
        return _SESSION_CALL(self, "sub", (a, b))

    def mul(self, a, b):
        """``a * b`` elementwise with the broadcasting of :meth:`add`."""
        return _SESSION_CALL(self, "mul", (a, b))

    def div(self, a, b):
        """``a / b`` elementwise with the broadcasting of :meth:`add`."""
        return _SESSION_CALL(self, "div", (a, b))

    def relu(self, x):
        """``max(x, 0)``."""
        return _SESSION_CALL(self, "relu", (x,))

    def sigmoid(self, x):
        """``1 / (1 + exp(-x))``."""
        return _SESSION_CALL(self, "sigmoid", (x,))

    def tanh(self, x):
        """The hyperbolic tangent."""
        return _SESSION_CALL(self, "tanh", (x,))

    def exp(self, x):
        """The natural exponential."""
        return _SESSION_CALL(self, "exp", (x,))

    def log(self, x):
        """The natural logarithm."""
        return _SESSION_CALL(self, "log", (x,))

    def sqrt(self, x):
        """The square root."""
        return _SESSION_CALL(self, "sqrt", (x,))

    def scale(self, x, factor):
        """``factor * x``."""
        return _SESSION_CALL(self, "scale", (x, factor))

    # ------------------------------------------------------------ shape and reductions
    def transpose(self, x, a=-2, b=-1):
        """``x`` with axes ``a`` and ``b`` swapped; the matrix transpose by
        default."""
        return _SESSION_CALL(self, "transpose", (x, a, b))

    def permute(self, x, axes):
        """``x`` with its axes reordered: output axis ``k`` is input axis
        ``axes[k]``.

        Example
        -------
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.zeros((2, 3, 4), dtype=np.float32))
        ...     s.shape(s.permute(x, (2, 0, 1)))
        (4, 2, 3)
        """
        return _SESSION_CALL(self, "permute", (x, axes))

    def reshape(self, x, shape):
        """``x``'s elements, row-major, in a new ``shape`` with the same
        number of elements; one dimension may be -1 and is inferred."""
        return _SESSION_CALL(self, "reshape", (x, shape))

    def flatten(self, x, start=1, end=-1):
        """``x`` with axes ``start`` to ``end`` (inclusive) merged into
        one; by default every axis after the first."""
        return _SESSION_CALL(self, "flatten", (x, start, end))

    def squeeze(self, x, axis=None):
        """``x`` without its length-1 axes (all of them, or those listed in
        ``axis``)."""
        return _SESSION_CALL(self, "squeeze", (x, axis))

    def unsqueeze(self, x, axis):
        """``x`` with a new length-1 axis at position ``axis``."""
        return _SESSION_CALL(self, "unsqueeze", (x, axis))

    def sum(self, x, axis=None, keepdims=None):
        """The sum over ``axis``.

        ``axis=None`` sums every element into a ``(1, 1)`` tensor; an
        integer or a tuple of integers sums over those axes (negative axes
        count from the end). ``keepdims=True`` keeps each summed axis with
        length 1 and ``False`` removes it; the default keeps it for a
        matrix and removes it otherwise, so ``sum(x, axis=0)`` of an
        ``(n, k)`` matrix is ``(1, k)``.
        """
        return _SESSION_CALL(self, "sum", (x, axis, keepdims))

    def mean(self, x, axis=None, keepdims=None):
        """The mean over ``axis``, with the axes and shapes of :meth:`sum`."""
        return _SESSION_CALL(self, "mean", (x, axis, keepdims))

    def max(self, x, axis=None, keepdims=None):
        """The largest value over ``axis``, with the axes and shapes of
        :meth:`sum`. A NaN is larger than any number; among equal values the
        first position wins, and the gradient flows to that position only."""
        return _SESSION_CALL(self, "max", (x, axis, keepdims))

    def softmax(self, x, axis=-1):
        """The softmax along ``axis``; by default the last axis (each row
        of a matrix)."""
        return _SESSION_CALL(self, "softmax", (x, axis))

    def log_softmax(self, x, axis=-1):
        """The log-softmax along ``axis``; by default the last axis."""
        return _SESSION_CALL(self, "log_softmax", (x, axis))

    # ------------------------------------------------------------ joining, splitting, picking
    def concat(self, xs, axis=0):
        """The tensors ``xs`` joined along ``axis``; every other axis must
        match."""
        return _SESSION_CALL(self, "concat", (xs, axis))

    def split(self, x, sizes_or_sections, axis=0):
        """``x`` cut along ``axis`` into a list of tensors.

        ``sizes_or_sections`` is the number of equal pieces, or a list of
        piece lengths that sum to the axis length. Each piece is a view of
        ``x`` (no copy); in a recording session the gradients of the pieces
        flow back into their places in ``x``'s gradient.
        """
        return _SESSION_CALL(self, "split", (x, sizes_or_sections, axis))

    def take(self, x, indices, axis=0):
        """The slices of ``x`` at ``indices`` along ``axis``.

        ``indices`` is an array of integers (any integer dtype) or a
        tensor made with :meth:`ids`, flattened in row-major order; the
        result replaces ``axis`` by one slice per index. An index outside
        ``[0, x.shape[axis])`` raises an error. In a recording session the
        gradient of ``x`` sums the gradients of every slice taken from each
        position, in ascending index position.
        """
        return _SESSION_CALL(self, "take", (x, indices, axis))

    # ------------------------------------------------------------ convolution and pooling
    def conv2d(self, x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        """A 2-D convolution (cross-correlation) of ``x``, as ``torch.nn.functional.conv2d``.

        ``x`` is ``(N, C, H, W)``, ``weight`` ``(out_channels, C // groups,
        kh, kw)`` and ``bias`` an optional tensor of ``out_channels`` values.
        ``stride``, ``padding`` and ``dilation`` are an integer or a pair
        ``(height, width)``: the input is padded with ``padding`` zeros at
        both ends of each axis, the kernel moves ``stride`` positions at a
        time and its taps are ``dilation`` positions apart. ``padding`` may
        also be ``'valid'`` (no padding) or ``'same'`` (the output keeps the
        input's size; it needs stride 1 and ``dilation * (k - 1)`` even on
        each axis). The result is ``(N, out_channels, H_out, W_out)`` with
        ``H_out = (H + 2 * padding - dilation * (kh - 1) - 1) // stride + 1``
        and ``W_out`` likewise. With ``groups`` greater than 1 the channels
        split into ``groups`` equal blocks and each block of outputs sees
        only its block of inputs; ``groups=C`` is a depthwise convolution.

        Example::

            y = s.conv2d(x, w, stride=1, padding=1, groups=4)
            z = s.conv2d(x, w, padding=(2, 1), dilation=(2, 1))
        """
        return _SESSION_CALL(self, "conv2d", (x, weight, bias, stride, padding, dilation, groups))

    def max_pool2d(self, x, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False,
                   return_indices=False):
        """The largest value of each window of an ``(N, C, H, W)`` tensor, as
        ``torch.nn.functional.max_pool2d``.

        ``kernel_size``, ``stride`` (by default ``kernel_size``), ``padding``
        and ``dilation`` are an integer for both axes or a ``(height,
        width)`` pair. Padded positions are never chosen; ``padding`` is at
        most half of the window. ``ceil_mode=True`` rounds the output size
        up, keeping a last window that starts inside the input. A NaN in a
        window wins, and of tied values the first in row-major window order
        receives the gradient. ``return_indices`` must be False.

        Example::

            y = s.max_pool2d(x, 3, stride=2, padding=1)
        """
        return _SESSION_CALL(self, "max_pool2d", (x, kernel_size, stride, padding, dilation, ceil_mode,
                                                  return_indices))

    def avg_pool2d(self, x, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True,
                   divisor_override=None):
        """The mean of each window of an ``(N, C, H, W)`` tensor, as
        ``torch.nn.functional.avg_pool2d``.

        ``kernel_size``, ``stride`` (by default ``kernel_size``) and
        ``padding`` are an integer for both axes or a ``(height, width)``
        pair; the zero padding is at most half of the window. Each window's
        sum is divided by its size clipped to the padded input, counting the
        padding when ``count_include_pad`` is True and only the input
        positions otherwise; ``divisor_override``, when given, divides every
        window instead. ``ceil_mode=True`` rounds the output size up.

        Example::

            y = s.avg_pool2d(x, 3, stride=2, padding=1, count_include_pad=False)
        """
        return _SESSION_CALL(self, "avg_pool2d", (x, kernel_size, stride, padding, ceil_mode, count_include_pad,
                                                  divisor_override))

    # ------------------------------------------------------------ more elementwise math
    def erf(self, x):
        """The error function."""
        return _SESSION_CALL(self, "erf", (x,))

    def gelu(self, x, approximate="none"):
        """The Gaussian error linear unit ``x * Phi(x)``, with ``Phi`` the
        standard normal distribution function; ``approximate='tanh'`` uses
        the tanh approximation
        ``0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x**3)))``."""
        return _SESSION_CALL(self, "gelu", (x, approximate))

    def softplus(self, x):
        """``log(1 + exp(x))``."""
        return _SESSION_CALL(self, "softplus", (x,))

    def silu(self, x):
        """``x * sigmoid(x)`` (also called swish)."""
        return _SESSION_CALL(self, "silu", (x,))

    def leaky_relu(self, x, alpha=0.01):
        """``x`` where ``x >= 0``, else ``alpha * x``."""
        return _SESSION_CALL(self, "leaky_relu", (x, alpha))

    def elu(self, x, alpha=1.0):
        """``x`` where ``x >= 0``, else ``alpha * (exp(x) - 1)``."""
        return _SESSION_CALL(self, "elu", (x, alpha))

    def hard_sigmoid(self, x, alpha=0.2, beta=0.5):
        """``alpha * x + beta`` clipped to ``[0, 1]``."""
        return _SESSION_CALL(self, "hard_sigmoid", (x, alpha, beta))

    def hard_swish(self, x):
        """``x * hard_sigmoid(x, alpha=1/6, beta=0.5)``."""
        return _SESSION_CALL(self, "hard_swish", (x,))

    def clip(self, x, min=None, max=None):
        """``x`` limited to ``[min, max]``; a bound left as None does not
        limit. A NaN stays NaN."""
        return _SESSION_CALL(self, "clip", (x, min, max))

    def abs(self, x):
        """The absolute value."""
        return _SESSION_CALL(self, "abs", (x,))

    def floor(self, x):
        """The largest integer not above ``x``. No gradient flows through it."""
        return _SESSION_CALL(self, "floor", (x,))

    def ceil(self, x):
        """The smallest integer not below ``x``. No gradient flows through it."""
        return _SESSION_CALL(self, "ceil", (x,))

    def round(self, x):
        """``x`` rounded to the nearest integer, a half to the even one (as
        ``numpy.round``). No gradient flows through it."""
        return _SESSION_CALL(self, "round", (x,))

    def sin(self, x):
        """The sine."""
        return _SESSION_CALL(self, "sin", (x,))

    def cos(self, x):
        """The cosine."""
        return _SESSION_CALL(self, "cos", (x,))

    def sign(self, x):
        """-1, 0 or 1 by the sign of ``x``. No gradient flows through it."""
        return _SESSION_CALL(self, "sign", (x,))

    def reciprocal(self, x):
        """``1 / x``."""
        return _SESSION_CALL(self, "reciprocal", (x,))

    def pow(self, x, exponent):
        """``x ** exponent`` elementwise, ``exponent`` a tensor that
        broadcasts with ``x`` as in :meth:`add`. A negative ``x`` takes an
        integer exponent. For a number exponent use :meth:`pow_scalar`."""
        return _SESSION_CALL(self, "pow", (x, exponent))

    def pow_scalar(self, x, exponent):
        """``x ** exponent`` for a number ``exponent``. A negative ``x``
        takes an integer exponent."""
        # a handle is an int too, so the number form is its own method
        return _SESSION_CALL(self, "pow_scalar", (x, exponent))

    def minimum(self, a, b):
        """The smaller of ``a`` and ``b`` elementwise, with the broadcasting
        of :meth:`add`. A NaN in either gives NaN; ``-0.0`` is below ``0.0``."""
        return _SESSION_CALL(self, "minimum", (a, b))

    def maximum(self, a, b):
        """The larger of ``a`` and ``b`` elementwise, with the broadcasting
        of :meth:`add`. A NaN in either gives NaN; ``0.0`` is above ``-0.0``."""
        return _SESSION_CALL(self, "maximum", (a, b))

    def where(self, condition, a, b):
        """``a`` where ``condition`` is nonzero, else ``b``; the three
        broadcast together as in NumPy. The gradient flows to ``a`` and
        ``b``."""
        return _SESSION_CALL(self, "where", (condition, a, b))

    def equal(self, a, b):
        """1.0 where ``a == b``, else 0.0, with the broadcasting of :meth:`add`."""
        return _SESSION_CALL(self, "equal", (a, b))

    def not_equal(self, a, b):
        """1.0 where ``a != b``, else 0.0."""
        return _SESSION_CALL(self, "not_equal", (a, b))

    def greater(self, a, b):
        """1.0 where ``a > b``, else 0.0."""
        return _SESSION_CALL(self, "greater", (a, b))

    def greater_equal(self, a, b):
        """1.0 where ``a >= b``, else 0.0."""
        return _SESSION_CALL(self, "greater_equal", (a, b))

    def less(self, a, b):
        """1.0 where ``a < b``, else 0.0."""
        return _SESSION_CALL(self, "less", (a, b))

    def less_equal(self, a, b):
        """1.0 where ``a <= b``, else 0.0."""
        return _SESSION_CALL(self, "less_equal", (a, b))

    def logical_not(self, x):
        """1.0 where ``x`` is zero, else 0.0."""
        return _SESSION_CALL(self, "logical_not", (x,))

    def logical_and(self, a, b):
        """1.0 where both ``a`` and ``b`` are nonzero, else 0.0."""
        return _SESSION_CALL(self, "logical_and", (a, b))

    def logical_or(self, a, b):
        """1.0 where ``a`` or ``b`` is nonzero, else 0.0."""
        return _SESSION_CALL(self, "logical_or", (a, b))

    def expand(self, x, shape):
        """``x`` broadcast to ``shape`` as NumPy broadcasts it (the result's
        shape is the broadcast of the two). The gradient sums back over the
        broadcast axes."""
        return _SESSION_CALL(self, "expand", (x, shape))

    def argmax(self, x, axis=-1, keepdims=False, int32=False):
        """The position of the largest value along ``axis``. A NaN is larger
        than any number and among equal values the first position wins.

        The positions are float values by default, so later operations can
        use them; ``int32=True`` stores them as int32 words instead, to read
        with ``s.numpy(h).view(np.int32)``. ``keepdims=True`` keeps the axis
        with length 1. No gradient flows through it.
        """
        return _SESSION_CALL(self, "argmax", (x, axis, keepdims, int32))

    def pad(self, x, pads, value=0.0, mode=None):
        """``x`` padded with ``value``, or by reflection or replication.

        ``pads`` lists two counts per axis, as ONNX ``Pad`` does: every
        axis's count before its first element, then every axis's count after
        its last one. A negative count removes elements instead.

        ``mode`` is ``'constant'`` (the default, also when ``None``),
        ``'reflect'`` or ``'replicate'``, as in
        ``torch.nn.functional.pad``. ``'reflect'`` mirrors ``x`` without
        repeating its edge value and ``'replicate'`` repeats the edge value;
        both pad an ``(N, C, L)`` or ``(N, C, H, W)`` tensor on its spatial
        axes only (the batch and channel counts are 0), take non-negative
        counts, and take no ``value``. A reflection count must be smaller
        than the axis it pads. The argument order is this method's own:
        ``value`` comes before ``mode``, and ``pads`` keeps the ONNX order
        above (PyTorch lists the last axis's pair first).

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.arange(4, dtype=np.float32).reshape(1, 1, 4))
        ...     s.numpy(s.pad(x, [0, 0, 2, 0, 0, 1], mode="reflect"))
        array([[[2., 1., 0., 1., 2., 3., 2.]]], dtype=float32)
        """
        return _SESSION_CALL(self, "pad", (x, pads, value, mode))

    def any(self, x, axis=None, keepdims=None):
        """1.0 where some element over ``axis`` is nonzero, else 0.0, with
        the axes and shapes of :meth:`sum`. A NaN counts as nonzero. No
        gradient flows through it."""
        return _SESSION_CALL(self, "any", (x, axis, keepdims))

    def all(self, x, axis=None, keepdims=None):
        """1.0 where every element over ``axis`` is nonzero, else 0.0, with
        the axes and shapes of :meth:`sum`. A NaN counts as nonzero. No
        gradient flows through it."""
        return _SESSION_CALL(self, "all", (x, axis, keepdims))

    def cumsum(self, x, axis, exclusive=False, reverse=False):
        """The running sum of ``x`` along ``axis``; the result has ``x``'s shape.

        ``exclusive=True`` leaves each position's own value out (the first
        position is 0) and ``reverse=True`` sums from the last position to
        the first, as ONNX ``CumSum`` does. The additions follow one fixed
        order, so the result has the same bits on every device. The
        gradient flows back to ``x``.

        >>> h = s.cumsum(s.tensor(np.ones((2, 4), dtype=np.float32)), axis=1)
        >>> s.numpy(h)[0]
        array([1., 2., 3., 4.], dtype=float32)
        """
        return _SESSION_CALL(self, "cumsum", (x, axis, exclusive, reverse))

    def index(self, x, indices, axes=None):
        """``x`` picked at several index tensors at once, as ``x[i, j]`` with
        integer arrays in NumPy or torch.

        ``indices`` lists tensors of integer positions (stored as float
        values, a negative one counting from the end of its axis), one for
        each of ``axes`` (ascending; by default the leading axes). The
        index tensors broadcast together; the result's axes are their
        broadcast shape followed by ``x``'s other axes, except that when the
        indexed axes are consecutive the broadcast axes stand where the
        first of them stood. A position outside its axis raises an error.
        The gradient flows back to ``x``; the index tensors take none.

        >>> x = s.tensor(np.arange(12, dtype=np.float32).reshape(3, 4))
        >>> i = s.tensor(np.array([[0, 2]], dtype=np.float32))
        >>> j = s.tensor(np.array([[1, 3]], dtype=np.float32))
        >>> s.numpy(s.index(x, (i, j)))
        array([[ 1., 11.]], dtype=float32)
        """
        return _SESSION_CALL(self, "index", (x, indices, axes))

    # ------------------------------------------------------------ layers
    def linear(self, x, weight, bias=None, activation=None):
        """A dense layer ``activation(x @ weight + bias)``.

        The last axis of ``x`` is the feature axis: an ``(..., inputs)``
        tensor gives ``(..., outputs)``.
        ``weight`` is ``(inputs, outputs)``, ``bias`` an optional
        ``(1, outputs)`` tensor, ``activation`` one of None, ``'relu'``,
        ``'sigmoid'``, ``'tanh'`` or ``'softmax'``.
        """
        return _SESSION_CALL(self, "linear", (x, weight, bias, activation))

    def layer_norm(self, x, weight, bias, eps=1e-5):
        """Normalize along the last axis to zero mean and unit variance,
        then scale by ``weight`` and shift by ``bias`` (both ``(1, features)``,
        the last axis's length)."""
        return _SESSION_CALL(self, "layer_norm", (x, weight, bias, eps))

    def dropout(self, x, p, seed=0, counter=0):
        """Zero each element with probability ``p`` and scale the rest by
        ``1 / (1 - p)``. The mask depends only on ``seed``, ``counter`` and
        the element position: use a new ``counter`` for every step."""
        return _SESSION_CALL(self, "dropout", (x, p, seed, counter))

    def _transformer_softmax(self, x):
        return _SESSION_CALL(self, "transformer_softmax", (x,))

    def _transformer_linear(self, x, weight):
        return _SESSION_CALL(self, "transformer_linear", (x, weight))

    def rms_norm(self, x, weight, eps=1e-6):
        """Normalize each last-axis row by its root mean square, then scale by weight."""
        return _SESSION_CALL(self, "rms_norm", (x, weight, eps))

    def rotary(self, x, head_dim, *, offset=0, theta=10000.0):
        """Apply full-width rotary embeddings to sequence-by-concatenated-head features."""
        return _SESSION_CALL(self, "rotary", (x, head_dim, offset, theta))

    # ------------------------------------------------------------ blocks
    def mamba_block(self, weights, *, version=1, batch_size=1, dt_limit=(0.0, float("inf")),
                    requires_grad=False):
        """Put one Mamba block on the device; returns the block.

        The block is the one :class:`mojolearn.Mamba1Block`,
        :class:`mojolearn.Mamba2Block` and :class:`mojolearn.Mamba3Block`
        run, so :meth:`mamba_step` returns the same bits as those classes
        for the same weights and input.

        Parameters
        ----------
        weights : list or tuple of arrays
            The block's weights in the order the block class lists them.
            For ``version=1``: ``norm.weight``, ``in_proj.weight``,
            ``conv1d.weight``, ``conv1d.bias``, ``x_proj.weight``,
            ``dt_proj.weight``, ``dt_proj.bias``, ``A_log``, ``D``,
            ``out_proj.weight``. For ``version=2``: ``block_norm.weight``,
            ``in_proj.weight``, ``conv1d.weight``, ``conv1d.bias``,
            ``dt_bias``, ``A_log``, ``D``, ``norm.weight``,
            ``out_proj.weight``. For ``version=3``: the nine arrays of
            :class:`mojolearn.Mamba3Block`, in its order. Shapes are those
            the block class documents; ``d_model`` is read from the first
            array.
        version : {1, 2, 3}, default 1
            Mamba-1, Mamba-2 or Mamba-3.
        batch_size : int, default 1
            Number of sequences the block's state holds.
        dt_limit : tuple of float, default (0.0, inf)
            Clamp ``(lo, hi)`` applied to dt. Used by ``version=2``.
        requires_grad : bool, default False
            Make the weights trainable (recording sessions only).

        Returns
        -------
        dict
            ``'weights'`` is the handle of one tensor holding every weight,
            ``'state'`` the handle of the block's state, which starts at
            zero. Pass the dict to :meth:`mamba_step`. With
            ``requires_grad=True`` pass ``block['weights']`` to :meth:`step`
            to train the block and to :meth:`grad` to read its gradient.

        Example
        -------
        >>> with ops.Session() as s:
        ...     block = s.mamba_block(weights, version=1, batch_size=2)
        ...     y = s.mamba_step(s.tensor(x), block)   # x: (2, tokens, d_model)
        """
        return _SESSION_CALL(self, "mamba_block", (weights, version, batch_size, dt_limit, requires_grad))

    def mamba_step(self, x, block):
        """Run a Mamba block over the next tokens; returns the output.

        ``x`` holds ``batch_size * tokens * d_model`` values, usually as a
        ``(batch_size, tokens, d_model)`` tensor; the result has ``x``'s
        shape. ``block`` comes from :meth:`mamba_block`. One token per call
        is a decode step and several tokens a prefill; the block's state is
        updated in place either way, so the next call continues the
        sequence.

        In a recording session each call starts from a zero state and is
        differentiable: after :meth:`backward`, :meth:`grad` of
        ``block['weights']`` and of ``x`` return the gradients.
        """
        return _SESSION_CALL(self, "mamba_step", (x, block))

    def attention_block(self, weights, *, n_heads, max_positions, batch_size=1, n_kv_heads=None, window=0,
                        requires_grad=False, rope_theta=10000.0, rope_scaling=None, rope_dim=None,
                        qkv_bias=False, o_bias=False, norm="rmsnorm", norm_eps=1e-6, norm_bias=False,
                        mlp="swiglu", mlp_bias=False, qk_norm=False, attn_softcap=None):
        """Put one transformer decoder block on the device; returns the block.

        The block is :class:`mojolearn.TransformerBlock` with its default
        options: input RMSNorm, causal self-attention with rotary position
        embeddings and grouped-query attention, residual, RMSNorm, a
        SiLU-gated MLP, residual. It keeps a key/value cache, so decoding a
        token costs the same at any position.

        Parameters
        ----------
        weights : list or tuple of arrays
            Nine arrays in this order, in the ``(out, in)`` layout:
            ``input_layernorm.weight``, ``post_attention_layernorm.weight``,
            ``q_proj.weight``, ``k_proj.weight``, ``v_proj.weight``,
            ``o_proj.weight``, ``gate_proj.weight``, ``up_proj.weight``,
            ``down_proj.weight``. ``d_model`` is read from the first array
            and the MLP width from ``gate_proj.weight``.
        n_heads : int
            Number of attention heads; ``d_model`` must be a multiple of it.
        max_positions : int
            The longest sequence the cache holds.
        batch_size : int, default 1
            Number of sequences the cache holds.
        n_kv_heads : int or None, default None
            Number of key/value heads; None means ``n_heads``.
        window : int, default 0
            Sliding-window length; 0 attends to every earlier position.
        requires_grad : bool, default False
            Make the weights trainable (recording sessions only).
        rope_theta, rope_scaling, rope_dim, qkv_bias, o_bias, norm, norm_eps, norm_bias, mlp, mlp_bias, qk_norm, attn_softcap
            The block options of :class:`mojolearn.TransformerBlock`, with
            the same meanings and defaults. An option that adds weights
            adds their arrays after the nine above, in this order:
            ``q_proj.bias``, ``k_proj.bias``, ``v_proj.bias`` (`qkv_bias`),
            ``o_proj.bias`` (`o_bias`), ``input_layernorm.bias``,
            ``post_attention_layernorm.bias`` (`norm_bias`),
            ``up_proj.bias``, ``down_proj.bias``, ``gate_proj.bias``
            (`mlp_bias`; the last only for a gated MLP), ``q_norm.weight``,
            ``k_norm.weight`` (`qk_norm`). An ungated MLP (``mlp='gelu'``
            or ``'gelu_tanh'``) has no ``gate_proj.weight``: leave it out.

        Returns
        -------
        dict
            ``'weights'`` is the handle of one tensor holding every weight
            and ``'state'`` the handle of the key/value cache, which starts
            empty. Pass the dict to :meth:`attention_step`.

        Example
        -------
        Two blocks stacked:

        >>> with ops.Session() as s:
        ...     first = s.attention_block(w0, n_heads=4, max_positions=64)
        ...     second = s.attention_block(w1, n_heads=4, max_positions=64)
        ...     h = s.attention_step(s.tensor(x), first)   # x: (1, tokens, d_model)
        ...     h = s.attention_step(h, second)
        """
        return _SESSION_CALL(self, "attention_block",
                             (weights, batch_size, n_heads, n_kv_heads, max_positions, window, requires_grad,
                              rope_theta, rope_scaling, rope_dim, qkv_bias, o_bias, norm, norm_eps, norm_bias,
                              mlp, mlp_bias, qk_norm, attn_softcap))

    def attention_step(self, x, block):
        """Run a transformer block over the next tokens; returns the output.

        ``x`` holds ``batch_size * tokens * d_model`` values, usually as a
        ``(batch_size, tokens, d_model)`` tensor; the result has ``x``'s
        shape. ``block`` comes from :meth:`attention_block`. The tokens are
        appended to the block's key/value cache: one token per call is a
        decode step, several a prefill, and decoding token by token gives
        the same bits as one prefill over the whole sequence.

        In a recording session each call starts from an empty cache and is
        differentiable: after :meth:`backward`, :meth:`grad` of
        ``block['weights']`` and of ``x`` return the gradients.
        """
        return _SESSION_CALL(self, "attention_step", (x, block))

    def small_mlp(self, x, weight1, bias1, weight2, bias2):
        """A two-layer perceptron ``relu(x @ weight1.T + bias1) @ weight2.T + bias2``.

        ``x`` is ``(rows, inputs)``, ``weight1`` ``(hidden, inputs)``,
        ``bias1`` holds ``hidden`` values, ``weight2`` is
        ``(outputs, hidden)`` and ``bias2`` holds ``outputs`` values; the
        result is ``(rows, outputs)``. One operation for the whole network
        and, in a recording session, one for its gradients. Its products are
        summed in a different order from two :meth:`linear` calls, so the
        two forms can differ in the last bits; each is the same on every
        vendor.
        """
        return _SESSION_CALL(self, "small_mlp", (x, weight1, bias1, weight2, bias2))

    def lm_head_loss(self, hidden, weight, codes):
        """Mean cross-entropy of ``hidden @ weight.T`` against class codes.

        ``hidden`` holds ``rows * width`` values, ``weight`` is
        ``(vocabulary, width)`` and ``codes`` holds one class code per row;
        the result is a ``(1, 1)`` tensor. The ``(rows, vocabulary)`` logits
        are never stored, so a large vocabulary needs no extra memory. In a
        recording session the loss is differentiable with respect to
        ``hidden`` and ``weight``.
        """
        return _SESSION_CALL(self, "lm_head_loss", (hidden, weight, codes))

    def lstm(self, x, weight_ih, weight_hh, bias_ih, bias_hh, h_0=None, c_0=None, lengths=None,
             reverse=False, return_state=False, *, weight_hr=None):
        """One LSTM layer over a whole sequence; returns every hidden state.

        ``x`` is ``(steps, batch, inputs)``, time first, as
        ``torch.nn.LSTM`` takes it by default. The weights have PyTorch's
        shapes and gate order (input, forget, cell, output):
        ``weight_ih`` ``(4 * hidden, inputs)``, ``weight_hh``
        ``(4 * hidden, hidden)``, ``bias_ih`` and ``bias_hh`` as
        ``(1, 4 * hidden)`` tensors. The result is ``(steps, batch,
        hidden)``. To stack layers, pass the result as the next layer's
        ``x``. In a recording session the layer is differentiable with
        respect to ``x`` and all four parameters.

        Parameters
        ----------
        h_0, c_0 : tensor or None, default None
            The initial hidden and cell states, each ``(batch, hidden)``
            (PyTorch's ``(1, batch, hidden)`` for one layer is accepted
            too). None starts that state at zero. For an unprojected LSTM
            these states are constants. With ``weight_hr``, the initial
            hidden state has width ``proj_size`` and the initial cell state
            has width ``hidden_size``. Gradients reach both initial states.
        lengths : tensor or None, default None
            One length per sequence (``batch`` values, each from 1 to
            ``steps``) for a batch of padded sequences. The steps of a
            sequence at or past its length are padding: their inputs are
            ignored and the state is carried through them unchanged, so
            the outputs there repeat the state of the sequence's last
            step, as a packed sequence in PyTorch gives.
        reverse : bool, default False
            Run the sequence from its last step to its first (from each
            sequence's own last step with ``lengths``); the outputs stay in
            time order. A bidirectional layer is the forward and the
            reverse layer joined on the last axis.
        return_state : bool, default False
            Also return the final states: ``(outputs, h_n, c_n)``,
            taken after the last step run (the first step when ``reverse``).
            With ``weight_hr``, both states carry gradients, with hidden width
            ``proj_size`` and cell width ``hidden_size``. Otherwise both have
            width ``hidden_size`` and only ``h_n`` carries a gradient.

        Examples
        --------
        A bidirectional layer::

            fwd = s.lstm(x, w_ih, w_hh, b_ih, b_hh, lengths=n)
            bwd = s.lstm(x, r_ih, r_hh, rb_ih, rb_hh, lengths=n, reverse=True)
            both = s.concat([fwd, bwd], axis=2)  # (steps, batch, 2 * hidden)

        One step at a time, carrying the state (each ``x_t`` is
        ``(1, batch, inputs)``)::

            h, c = None, None
            for x_t in steps:
                y, h, c = s.lstm(x_t, w_ih, w_hh, b_ih, b_hh, h_0=h, c_0=c, return_state=True)

        For a projected LSTM pass ``weight_hr`` shaped ``(proj_size, hidden_size)``,
        with ``0 < proj_size < hidden_size``. The recurrent weight has shape
        ``(4 * hidden_size, proj_size)``. The layer projects the hidden state
        before feeding it to the next step. Outputs and hidden states have
        width ``proj_size``, and cell states keep width ``hidden_size``.
        Both returned states carry gradients in a recording session.
        When lengths are supplied on a GPU, their range and integrality are
        checked on device. Session reads one status word before each projected
        sequence, including on replay, since lengths may be device-computed.
        The recurrent steps need no host synchronization.

        Projected layers use the same per-step products for a single step
        and a whole sequence. For unprojected layers the step and sequence
        paths agree bit for bit when ``inputs`` is at most 64.
        """
        return _SESSION_CALL(self, "lstm", (x, weight_ih, weight_hh, bias_ih, bias_hh, h_0, c_0, lengths,
                                            reverse, return_state, weight_hr))

    def gru(self, x, weight_ih, weight_hh, bias_ih, bias_hh, h_0=None, lengths=None, reverse=False,
            return_state=False):
        """One GRU layer over a whole sequence; returns every hidden state.

        As :meth:`lstm`, with PyTorch's GRU gate order (reset, update, new):
        ``weight_ih`` is ``(3 * hidden, inputs)``, ``weight_hh``
        ``(3 * hidden, hidden)`` and each bias ``(1, 3 * hidden)``. There
        is no cell state: ``return_state=True`` returns ``(outputs, h_n)``.

        One step at a time, carrying the state, gives the same bits as the
        whole sequence in one call when ``inputs`` is at most 64::

            h = None
            for x_t in steps:
                y, h = s.gru(x_t, w_ih, w_hh, b_ih, b_hh, h_0=h, return_state=True)
        """
        return _SESSION_CALL(self, "gru", (x, weight_ih, weight_hh, bias_ih, bias_hh, h_0, None, lengths,
                                           reverse, return_state))

    def rnn(self, x, weight_ih, weight_hh, bias_ih, bias_hh, h_0=None, lengths=None, reverse=False,
            return_state=False):
        """One tanh RNN layer over a whole sequence; returns every hidden state.

        As :meth:`gru`, with ``weight_ih`` ``(hidden, inputs)``,
        ``weight_hh`` ``(hidden, hidden)`` and each bias ``(1, hidden)``.
        """
        return _SESSION_CALL(self, "rnn", (x, weight_ih, weight_hh, bias_ih, bias_hh, h_0, None, lengths,
                                           reverse, return_state))

    def conv_block(self, x, weight, bias, *, padding=0, pool_size=None):
        """A convolution block ``max_pool(relu(conv2d(x, weight) + bias))``.

        ``x`` is ``(N, C, H, W)``, ``weight`` ``(out_channels, C, k, k)``
        and ``bias`` holds ``out_channels`` values. The convolution has
        stride 1 and zero ``padding`` on every side; ``pool_size=p`` adds a
        ``p`` by ``p`` max pool with stride ``p``, and None leaves the pool
        out. One operation for the whole block, as
        :class:`mojolearn.CNNClassifier` runs it, and one for its gradients
        in a recording session.
        """
        return _SESSION_CALL(self, "conv_block", (x, weight, bias, padding, pool_size))

    def conv_linear(self, x, weight, bias):
        """A dense layer ``x @ weight.T + bias`` in PyTorch's layout.

        ``x`` holds ``rows * inputs`` values (a ``(N, C, H, W)`` block
        output is read as ``N`` rows), ``weight`` is ``(outputs, inputs)``
        as in ``torch.nn.Linear`` and ``bias`` holds ``outputs`` values. It
        is the output layer :class:`mojolearn.CNNClassifier` puts after its
        convolution blocks.
        """
        return _SESSION_CALL(self, "conv_linear", (x, weight, bias))

    def lm_embedding(self, table, ids, padding_idx=None):
        """Rows of ``table`` picked by a tensor of token ids.

        The values are those of :meth:`embedding`. ``ids`` is a tensor made
        with :meth:`ids`. In a recording session the gradient of ``table``
        is computed with the method the language-model trainers use, which
        is faster for a long sequence over a large vocabulary; it gives the
        same gradient bits as :meth:`embedding`.
        """
        return _SESSION_CALL(self, "lm_embedding", (table, ids, padding_idx))

    def lm_rows(self, batch_size, eos_token_id=None):
        """Create the bookkeeping of one text generation; returns its handle.

        It records, for each of ``batch_size`` sequences, whether it has
        finished and how many tokens it has produced. ``eos_token_id`` is
        an id, or a list of ids, that ends a sequence. Pass the handle to
        :meth:`lm_pick` and :meth:`lm_alive`.
        """
        return _SESSION_CALL(self, "lm_rows", (batch_size, eos_token_id))

    def lm_pick(self, logits, rows, *, pad_token_id=0, do_sample=False, temperature=1.0, top_k=0,
                top_p=1.0, seed=0):
        """Choose the next token of every sequence; returns the ids.

        ``logits`` is ``(batch_size, tokens, vocabulary)`` or
        ``(batch_size, vocabulary)``; the last position of each sequence is
        read. The result is a ``(batch_size, 1)`` tensor of int32 ids, as
        :meth:`ids` makes: feed it to :meth:`lm_embedding` for the next
        step. A finished sequence gets ``pad_token_id``.

        ``do_sample=False`` takes the largest logit (the lowest id on a
        tie). ``do_sample=True`` samples after ``temperature``, ``top_k``
        (0 keeps every token) and ``top_p``, as in
        :meth:`mojolearn.CausalLM.generate`; the draw depends only on
        ``seed``, the sequence and its position, so it is the same on every
        vendor. ``rows`` (from :meth:`lm_rows`) is updated in place.
        """
        return _SESSION_CALL(self, "lm_pick",
                             (logits, rows, pad_token_id, do_sample, temperature, top_k, top_p, seed))

    def lm_alive(self, ids, rows):
        """Whether the generation should continue, as a ``(1, 1)`` tensor.

        1.0 while at least one sequence is unfinished, else 0.0. ``ids`` is
        the result of :meth:`lm_pick`. Capture it as the condition of
        :meth:`Program.while_loop` to stop a decode loop on the device.
        """
        return _SESSION_CALL(self, "lm_alive", (ids, rows))

    # ------------------------------------------------------------ data steps
    def permutation(self, n, seed=0, epoch=0):
        """A random order of the rows ``0 .. n-1`` as an ``(n, 1)`` tensor,
        determined by ``seed`` and ``epoch``."""
        return _SESSION_CALL(self, "permutation", (n, seed, epoch))

    def gather_rows(self, x, indices, start=0, count=None):
        """The rows of ``x`` listed in ``indices[start:start + count]``.

        ``indices`` is a :meth:`permutation` of at most ``x``'s row count.
        The result carries no gradient.
        """
        return _SESSION_CALL(self, "gather_rows", (x, indices, start, count))

    def embedding(self, table, ids, padding_idx=None):
        """Rows of ``table`` picked by integer ``ids``: ``table[ids]``.

        ``table`` is a ``(num_embeddings, embedding_dim)`` tensor and ``ids``
        an array of integers (any integer dtype) in ``[0, num_embeddings)``
        or a tensor of them made with :meth:`ids`, flattened in row-major
        order;
        the result has one row per id. An id outside that range raises an
        error. In a recording session the gradient of ``table`` sums, for
        each row, the gradients of every position that picked it, in
        ascending position order, and row ``padding_idx`` gets a zero
        gradient.

        Example
        -------
        >>> with ops.Session(record=True) as s:
        ...     w = s.tensor(np.ones((10, 4), dtype=np.float32), requires_grad=True)
        ...     x = s.embedding(w, np.array([3, 1, 3]))
        ...     s.backward(s.sum(x))
        ...     g = s.grad(w)
        """
        return _SESSION_CALL(self, "embedding", (table, ids, padding_idx))

    # ------------------------------------------------------------ losses (differentiable)
    def mse(self, prediction, target, reduction="mean", weight=None):
        """The squared error, averaged or summed: a ``(1, 1)`` tensor.

        ``weight`` (None or a tensor) weights each term: one value per
        element of ``prediction``, or one per row (``(rows, 1)``, the rows
        of the ``(rows, last axis)`` view). The mean is then
        ``sum(weight * term) / sum(weight)`` and the sum
        ``sum(weight * term)``; a weight of 0 leaves the term out, so a 0/1
        weight is a mask. The weight takes no gradient. A total weight of
        zero gives a loss of 0 and zero gradients (the smallest normal
        float32, 2**-126, is added to the total, which changes no result
        for a total above 2**-100).

        To average over several batches as one, take each batch's weighted
        sum (``reduction="sum"``) and its total weight (:meth:`sum` of the
        weight) and divide the totals, so a batch of 2 real tokens and one
        of 20 count every token once::

            num_a = s.cross_entropy(logits_a, codes_a, reduction="sum", weight=mask_a)  # 2 tokens
            num_b = s.cross_entropy(logits_b, codes_b, reduction="sum", weight=mask_b)  # 20 tokens
            loss = s.div(s.add(num_a, num_b), s.add(s.sum(mask_a), s.sum(mask_b)))
        """
        return _SESSION_CALL(self, "mse", (prediction, target, reduction, weight))

    def mae(self, prediction, target, reduction="mean", weight=None):
        """The absolute error, averaged or summed; ``weight`` as in
        :meth:`mse`."""
        return _SESSION_CALL(self, "mae", (prediction, target, reduction, weight))

    def huber(self, prediction, target, delta=1.0, reduction="mean", weight=None):
        """The Huber loss with threshold ``delta``, averaged or summed;
        ``weight`` as in :meth:`mse`."""
        return _SESSION_CALL(self, "huber", (prediction, target, delta, reduction, weight))

    def bce_with_logits(self, logits, target, reduction="mean", weight=None):
        """Binary cross-entropy of ``sigmoid(logits)`` against targets in
        ``[0, 1]``, computed stably from the logits; ``weight`` as in
        :meth:`mse` (for example 0 on padded steps and 30 on positives)."""
        return _SESSION_CALL(self, "bce_with_logits", (logits, target, reduction, weight))

    def cross_entropy(self, logits, codes, reduction="mean", weight=None, probabilities=False):
        """Softmax cross-entropy of ``(..., classes)`` logits against class
        codes (the class index as a float), one per position of the leading
        axes: ``(rows, 1)`` codes for ``(rows, classes)`` logits.

        ``weight`` (None or a tensor) holds one value per position (the
        codes' count); the mean is ``sum(weight * loss) / sum(weight)``, as
        ``torch.nn.CrossEntropyLoss`` normalizes a weighted mean, and the
        rest as in :meth:`mse`.

        With ``probabilities=True``, ``codes`` is instead a target
        distribution with the logits' shape (soft labels: distillation, label
        smoothing, mixup), the class probabilities torch accepts: the loss of
        a position is ``-sum(target * log_softmax(logits))`` over the classes,
        averaged over the positions (or summed); ``weight`` works the same
        way. The gradient flows to the logits and to the target.

        >>> t = s.tensor(np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float32))
        >>> loss = s.cross_entropy(logits, t, probabilities=True)
        """
        return _SESSION_CALL(self, "cross_entropy", (logits, codes, reduction, weight, probabilities))

    # ------------------------------------------------------------ metrics (values)
    def accuracy(self, y_true, prediction):
        """The fraction of rows classified correctly, as a float.

        ``y_true`` holds class codes ``(n, 1)``; ``prediction`` holds codes
        ``(n, 1)`` or scores ``(n, classes)`` (the first highest wins)."""
        return _SESSION_CALL(self, "accuracy", (y_true, prediction))

    def log_loss(self, y_true, probability):
        """The mean negative log-likelihood of the class codes ``(n, 1)``
        under the probabilities ``(n, classes)`` (or ``(n, 1)``, the
        positive class), as a float."""
        return _SESSION_CALL(self, "log_loss", (y_true, probability))

    def roc_auc(self, y_true, scores):
        """The area under the ROC curve of binary labels ``(n, 1)`` (1
        positive) against scores ``(n, 1)``, as a float."""
        return _SESSION_CALL(self, "roc_auc", (y_true, scores))

    # ------------------------------------------------------------ gradients
    def backward(self, loss, accumulate=False, create_graph=False):
        """Differentiate the ``(1, 1)`` tensor ``loss`` with respect to every
        input made with ``requires_grad=True`` (recording sessions only).

        Parameters
        ----------
        loss : int
            Handle of a ``(1, 1)`` tensor.
        accumulate : bool, default False
            Add to the gradients of the previous backward instead of
            replacing them.
        create_graph : bool, default False
            Record the gradient computation itself, so each gradient is a
            tensor (:meth:`grad_tensor`) you can keep computing with and
            differentiate again with a second backward. Cannot be combined
            with ``accumulate=True``: add the previous gradient tensor with
            :meth:`add` instead.

        Example
        -------
        The second derivative of ``x ** 3`` at ``x = 2`` is ``12``:

        >>> with ops.Session(record=True) as s:
        ...     x = s.tensor(np.array([[2.0]], dtype=np.float32), requires_grad=True)
        ...     y = s.mul(s.mul(x, x), x)
        ...     s.backward(y, create_graph=True)
        ...     s.backward(s.grad_tensor(x))
        ...     d2 = s.grad(x)
        """
        return _SESSION_CALL(self, "backward", (loss, accumulate, create_graph))

    def grad(self, h):
        """The gradient of tensor ``h`` from the last :meth:`backward`, as a
        float32 array of its shape."""
        return _SESSION_CALL(self, "grad", (h,))

    def grad_tensor(self, h):
        """The gradient of tensor ``h`` from the last
        ``backward(..., create_graph=True)``, as a tensor handle.

        Unlike :meth:`grad`, which copies the values back as an array, the
        handle stays on the device and is differentiable: use it in further
        operations and call :meth:`backward` on a scalar built from it to
        get second derivatives. Raises if the last backward did not record
        its gradients.
        """
        return _SESSION_CALL(self, "grad_tensor", (h,))

    def vjp(self, output, inputs, v, create_graph=False):
        """The vector-Jacobian products of ``output`` for the seed ``v``.

        Parameters
        ----------
        output : int
            Handle of the tensor to differentiate, of any shape.
        inputs : int or list of int
            The tensors to differentiate with respect to; each must be made
            with ``requires_grad=True`` or computed from one.
        v : int
            Handle of a tensor of ``output``'s shape.
        create_graph : bool, default False
            Return differentiable tensors that a later backward can
            differentiate again.

        Returns
        -------
        list of int
            One handle per input, of that input's shape: ``J^T v``, where
            ``J`` is the Jacobian of ``output`` with respect to the input.
            Like :meth:`backward`, it replaces the gradients :meth:`grad`
            returns.

        Example
        -------
        >>> with ops.Session(record=True) as s:
        ...     x = s.tensor(np.ones((3, 2), dtype=np.float32), requires_grad=True)
        ...     y = s.tanh(x)
        ...     (jt_v,) = s.vjp(y, [x], s.full((3, 2), 1.0))
        ...     values = s.numpy(jt_v)
        """
        return _SESSION_CALL(self, "vjp", (output, inputs, v, create_graph))

    def jvp(self, output, inputs, u):
        """The Jacobian-vector product of ``output`` along the directions ``u``.

        Parameters
        ----------
        output : int
            Handle of the tensor to differentiate, of any shape.
        inputs : int or list of int
            The tensors to differentiate with respect to; each must be made
            with ``requires_grad=True`` or computed from one.
        u : int or list of int
            One direction per input, each of its input's shape.

        Returns
        -------
        int
            Handle of a tensor of ``output``'s shape: the sum over the
            inputs of ``J u``, where ``J`` is the Jacobian of ``output`` with
            respect to that input. It replaces the gradients :meth:`grad`
            returns.

        Example
        -------
        >>> with ops.Session(record=True) as s:
        ...     x = s.tensor(np.ones((3, 2), dtype=np.float32), requires_grad=True)
        ...     y = s.tanh(x)
        ...     j_u = s.numpy(s.jvp(y, [x], [s.full((3, 2), 1.0)]))
        """
        return _SESSION_CALL(self, "jvp", (output, inputs, u))

    def hvp(self, loss, params, v):
        """The Hessian-vector products of a scalar ``loss`` along ``v``.

        Parameters
        ----------
        loss : int
            Handle of a ``(1, 1)`` tensor.
        params : int or list of int
            The tensors the Hessian is taken with respect to; each must be
            made with ``requires_grad=True`` or computed from one.
        v : int or list of int
            One direction per parameter, each of its parameter's shape.

        Returns
        -------
        list of int
            One handle per parameter, of its shape: the parameter's block of
            ``H v``, where ``H`` is the Hessian of ``loss`` with respect to
            all of ``params`` together. Where the loss has no curvature the
            result is zeros. It replaces the gradients :meth:`grad` returns.

        Example
        -------
        >>> rng = np.random.default_rng(0)
        >>> with ops.Session(record=True) as s:
        ...     x = s.tensor(rng.standard_normal((16, 3), dtype=np.float32))
        ...     y = s.tensor(rng.standard_normal((16, 1), dtype=np.float32))
        ...     w = s.tensor(np.zeros((3, 1), dtype=np.float32), requires_grad=True)
        ...     loss = s.mse(s.linear(x, w, activation="tanh"), y)
        ...     (hv,) = s.hvp(loss, [w], [s.full((3, 1), 1.0)])
        ...     values = s.numpy(hv)
        """
        return _SESSION_CALL(self, "hvp", (loss, params, v))

    # ------------------------------------------------------------ captured programs
    def capture(self, inputs, outputs):
        """Capture the operations that compute ``outputs`` from ``inputs``
        as a :class:`Program` that runs again on new arrays in one call.

        The session must not record (``Session(record=False)``). Every
        operation since the last :meth:`reset` that ``outputs`` depend on is
        kept, in order, with its arguments; tensors made with
        :meth:`tensor` that the outputs read and that are not inputs are the
        program's parameters, read where they are at each run (so a
        :meth:`step` between runs is seen by the next run). :meth:`embedding`
        and :meth:`take` are captured when their ids are a tensor made with
        :meth:`ids` (name it as an input to run on new ids); called with an
        index array they cannot be captured.

        Parameters
        ----------
        inputs : int or list of int
            Handles of the tensors that :meth:`Program.run` replaces with
            new arrays, in the order ``run`` takes them.
        outputs : int or list of int
            Handles of the tensors ``run`` returns.

        Returns
        -------
        Program

        Examples
        --------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> rng = np.random.default_rng(0)
        >>> with ops.Session() as s:
        ...     x = s.tensor(rng.standard_normal((16, 4), dtype=np.float32))
        ...     w = s.tensor(rng.standard_normal((4, 3), dtype=np.float32))
        ...     p = s.softmax(s.linear(x, w, activation="tanh"))
        ...     model = s.capture(inputs=[x], outputs=[p])
        ...     probs = model.run(rng.standard_normal((16, 4), dtype=np.float32))
        """
        return _SESSION_CALL(self, "capture", (inputs, outputs))

    def run(self, program, *arrays, dynamic_shapes=False, optimize=False):
        """Run ``program`` on new input arrays: one call that uploads them,
        runs every captured operation on the device and returns the outputs.

        ``arrays`` are in the order of ``capture``'s ``inputs``, each of the
        shape the captured input had (any dtype :meth:`tensor` takes; an
        input made with :meth:`ids` takes an integer array). The
        outputs are the values the same operations give when called one by
        one, to the bit. Returns one float32 array for a program with one
        output, else a tuple of arrays.

        With ``dynamic_shapes=True``, input dimensions may change while
        their ranks stay fixed. The captured operations and parameter
        shapes must accept the new dimensions. Output shapes are computed
        natively. A captured reshape should use ``-1`` for an inferred
        dimension when its element count can change.
        """
        return _SESSION_CALL(self, "program_run", (program, arrays, dynamic_shapes, optimize))

    # nn-blocks-scan begin
    def scan(self, cell, xs, init_state, *, params=None, reverse=False, lengths=None, counter=0,
             checkpoint_every=None):
        """Apply a captured cell at every step of a sequence, carrying its state.

        ``cell`` is a :class:`Program` captured with
        ``inputs=[state_1, ..., state_k, x_t]`` and
        ``outputs=[next_state_1, ..., next_state_k, y_t]``: one step of any
        recurrence written with this session's operations (a custom RNN or
        LSTM cell, a state-space update, a filter). ``scan`` runs it once per
        step of ``xs``, on the device, in one call: step ``t`` reads
        ``xs[t]`` and the state the previous step returned, the state stays
        on the device between steps and nothing is read back. Like
        ``jax.lax.scan`` and PyTorch's recurrent layers, the outputs are
        stacked with the steps first.

        In a recording session (``Session(record=True)``) the scan is
        differentiable: :meth:`backward` reaches ``init_state``, ``xs`` and
        every tensor in ``params``, and :meth:`step` trains them. The
        gradient keeps every step's values (backward through time). In an
        inference session the scan is captured with the rest of the model
        by :meth:`capture`, and a saved program keeps the cell. A cell can
        call a :meth:`custom` operation. Each step uses its own saved tensors
        and incoming gradient, including when checkpointed steps are replayed.

        Parameters
        ----------
        cell : Program
            The step, captured from an inference session.
        xs : int
            The handle of a ``(steps, ...)`` tensor; ``xs[t]`` must have the
            shape of the cell's last input.
        init_state : int or sequence of int
            The initial state tensors, in the cell's input order, each of
            the shape the cell's input had. A sequence may be empty (a map
            over the steps).
        params : sequence of int, optional
            Tensors of this session for the tensors the cell reads as
            parameters (:attr:`Program.params`), in that order and of the
            same shapes. Required when the cell was captured in another
            session (for example, a training session's own trainable
            weights); by default the cell reads its own parameters.
        reverse : bool, default False
            Run from the last step to the first. The outputs keep their
            time order (``ys[t]`` belongs to ``xs[t]``), and the final state
            is the state after step 0.
        lengths : int, optional
            The handle of one length per sequence (float values), for ``xs``
            of shape ``(steps, batch, ...)`` and states and outputs with the
            batch first. A sequence's steps at or past its length keep its
            state and give zero outputs, as a packed sequence in PyTorch.
        counter : int, default 0
            The random key of this call: a :meth:`dropout` inside the cell
            draws a new mask at every step, from its own seed, this key and
            the step index (not from the sequence length). Use a new
            ``counter`` for every training step, as with :meth:`dropout`;
            :meth:`Program.fit` advances it every minibatch by itself.
        checkpoint_every : int, optional
            In a recording session, keep the state only at every
            ``checkpoint_every``-th step and recompute the steps in between
            during :meth:`backward` (activation checkpointing, as
            :meth:`checkpoint` does for one segment). The gradients and the
            trained parameters are the same, to the bit, as without it; a
            dropout in the cell replays the same masks. For ``T`` steps,
            ``a`` values kept per step and a state of ``s`` values, the
            recorded graph keeps about ``(T / k) s + k a`` values instead of
            ``T a`` (least near ``k = sqrt(T s / a)``), at the price of one
            more forward of every step. Every cell output must be computed
            by the cell (not an input or a parameter returned unchanged),
            and ``lengths`` must not need a gradient. ``None`` keeps every
            step.

        Returns
        -------
        tuple
            ``(ys, final_state)``: ``ys`` the ``(steps, ...)`` outputs, and
            ``final_state`` one handle when ``init_state`` was one handle,
            else a tuple of handles.

        Examples
        --------
        A tanh RNN cell, trained through a scan:

        >>> import numpy as np
        >>> from mojolearn import ops
        >>> rng = np.random.default_rng(0)
        >>> W = (0.3 * rng.standard_normal((3, 4))).astype(np.float32)
        >>> U = (0.3 * rng.standard_normal((4, 4))).astype(np.float32)
        >>> with ops.Session() as c:
        ...     h, x = c.tensor(np.zeros((2, 4), np.float32)), c.tensor(np.zeros((2, 3), np.float32))
        ...     h2 = c.tanh(c.add(c.matmul(x, c.tensor(W)), c.matmul(h, c.tensor(U))))
        ...     cell = c.capture(inputs=[h, x], outputs=[h2, h2])
        ...     with ops.Session(record=True) as s:
        ...         w, u = s.tensor(W, requires_grad=True), s.tensor(U, requires_grad=True)
        ...         xs = s.tensor(rng.standard_normal((5, 2, 3), dtype=np.float32))
        ...         ys, h_n = s.scan(cell, xs, s.tensor(np.zeros((2, 4), np.float32)), params=[w, u])
        ...         s.backward(s.mean(s.mul(ys, ys)))
        ...         s.step(s.optimizer("adam", lr=0.01), [w, u])
        """
        return _SESSION_CALL(self, "scan", (cell, xs, init_state, params, reverse, lengths, counter,
                                             checkpoint_every))
    # nn-blocks-scan end

    # activation-ckpt begin
    def checkpoint(self, segment, *inputs, params=None, counter=0, recompute=True):
        """Run a captured segment without keeping its intermediate values;
        the backward recomputes them.

        Like ``torch.utils.checkpoint.checkpoint(segment, *inputs)``: in a
        recording session (``Session(record=True)``) the call keeps only
        the segment's inputs and outputs, and :meth:`backward` runs the
        segment's forward again from the inputs, then its backward. The
        gradients and the trained parameters are the same, to the bit, as
        with ``recompute=False`` (every value kept), on every device; a
        :meth:`dropout` inside the segment replays the same mask in the
        recompute. Use it to train a
        deeper or wider model in a fixed memory budget: for ``N`` segments
        that each keep ``A`` values and return ``O``, the recorded graph
        keeps about ``2 N O + A`` values instead of ``N A``, at the price
        of one more forward of each segment. In an inference session the
        segment simply runs, and :meth:`capture` keeps the checkpoint, so
        :meth:`Program.fit` trains the captured model checkpointed.

        Parameters
        ----------
        segment : Program
            The segment, captured from an inference session with
            :meth:`capture`: any operations of a session except a
            :meth:`scan`, a :meth:`custom` operation, a nested
            ``checkpoint`` and the step and generation operations. Each
            output must be computed by the segment.
        *inputs : int
            Handles of this session for the segment's inputs, in capture
            order and of the captured shapes.
        params : sequence of int, optional
            Tensors of this session for the tensors the segment reads as
            parameters (:attr:`Program.params`), in that order. Required
            when the segment was captured in another session (for example,
            a training session's own trainable weights); by default the
            segment reads its own parameters.
        counter : int, default 0
            The random key of this call: a :meth:`dropout` inside the
            segment draws its mask from its own seed, this key and its
            position. Use a new ``counter`` for every training step;
            :meth:`Program.fit` advances it every minibatch by itself.
        recompute : bool, default True
            ``False`` keeps the segment's values like ordinary operations
            (the same results, more memory).

        Returns
        -------
        int or tuple of int
            One handle per output of the segment.

        Examples
        --------
        Two tanh layers, checkpointed, then trained:

        >>> import numpy as np
        >>> from mojolearn import ops
        >>> rng = np.random.default_rng(0)
        >>> W1 = (0.3 * rng.standard_normal((4, 8))).astype(np.float32)
        >>> W2 = (0.3 * rng.standard_normal((8, 4))).astype(np.float32)
        >>> with ops.Session() as c:
        ...     x = c.tensor(np.zeros((16, 4), np.float32))
        ...     w1, w2 = c.tensor(W1), c.tensor(W2)
        ...     y = c.tanh(c.matmul(c.tanh(c.matmul(x, w1)), w2))
        ...     block = c.capture(inputs=[x], outputs=[y])
        ...     with ops.Session(record=True) as s:
        ...         v1 = s.tensor(W1, requires_grad=True)
        ...         v2 = s.tensor(W2, requires_grad=True)
        ...         h = s.tensor(rng.standard_normal((16, 4), dtype=np.float32))
        ...         h = s.checkpoint(block, h, params=[v1, v2])
        ...         s.backward(s.mean(s.mul(h, h)))
        ...         s.step(s.optimizer("adam", lr=0.01), [v1, v2])
        """
        return _SESSION_CALL(self, "checkpoint", (segment, inputs, params, counter, recompute))
    # activation-ckpt end

    def load_partitioned(self, path, devices=(0,)):
        """Restore a complete partitioned program onto physical devices."""
        return _SESSION_CALL(self, "load_partitioned", (path, devices))

    def load_distributed(self, path, devices=(0,)):
        """Restore a complete distributed program onto the given devices."""
        return _SESSION_CALL(self, "load_distributed", (path, devices))

    def load_control(self, path):
        """Load control components and shared parameters from one checkpoint."""
        return _SESSION_CALL(self, "load_control", (path,))

    def load_training(self, path, *, source=None):
        """Resume training from a checkpoint written by :meth:`Program.save_training`.

        One call restores the program, its parameters (new tensors of this
        session), the optimizer with its parameter groups, schedule and
        every state, so the next :meth:`Program.fit` step is the step an
        uninterrupted run would take, with the same batches and the same
        dropout masks. The session must not record.

        Parameters
        ----------
        path : str or path-like
            The checkpoint file.
        source : BatchSource or None
            The batch source the training read. It must be opened on the
            same sealed data (:meth:`BatchSource.seal`; other data with
            the same record lengths is refused) with the same
            ``batch_size``, ``bucket_batches``, ``shuffle``, ``seed``,
            ``inputs`` and ``target``; its position becomes the saved one
            (the last batch that was trained, not one read ahead).

        Returns
        -------
        dict
            ``{"program": Program, "optimizer": int, "parameters": list}``,
            the parameters in the program's order.

        Examples
        --------
        >>> state = session.load_training("run.ckpt", source=source)  # doctest: +SKIP
        >>> state["program"].fit(source=source, optimizer=state["optimizer"], loss="output", steps=1)  # doctest: +SKIP
        """
        return _SESSION_CALL(self, "load_training", (path, source))

    def load_program(self, path):
        """Load a :class:`Program` saved with :meth:`Program.save`.

        Its parameters become new tensors of this session. The session must
        not record. A program saved on one install loads on any other,
        a GPU install or the CPU-only install, and gives the same outputs.
        """
        return _SESSION_CALL(self, "load_program", (path,))

    # ------------------------------------------------------------ checkpoints
    def save_state(self, path, params, optimizer=None, *, seed=0, epoch=0, step=0):
        """Save parameters, optimizer state and training counters to ``path``.

        Together with :meth:`load_state` this resumes a custom training
        loop exactly: the parameters and the optimizer's buffers are saved
        word for word, and ``seed``, ``epoch`` and ``step`` are the counters
        your loop passes to :meth:`permutation` and :meth:`dropout`, so the
        resumed loop draws the same row orders and dropout masks it would
        have drawn without stopping. A file saved on one GPU vendor (or on
        the CPU) resumes to the same values on another. Every optimizer
        :meth:`optimizer` creates is covered, with all of its state
        buffers: ``'sgd'``, ``'adam'``, ``'adamw'``, ``'rmsprop'``
        (including ``centered=True`` with momentum, which keeps three),
        ``'adagrad'``, ``'adamax'``, ``'nadam'`` and ``'lion'``. The
        optimizer's settings and schedule are not in the file: create the
        optimizer again with the same settings before :meth:`load_state`.
        The file is written beside ``path`` and moved over it when it is
        complete, so an interrupted save leaves the previous file intact.

        Parameters
        ----------
        path : str or path-like
            Destination file.
        params : list of int
            The parameter handles, in the order :meth:`load_state` returns
            them.
        optimizer : optimizer handle or None, default None
            The optimizer from :meth:`optimizer` whose state is saved with
            the parameters.
        seed, epoch, step : int, default 0
            Your loop's random seed and counters, returned by
            :meth:`load_state`.

        Examples
        --------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> rng = np.random.default_rng(0)
        >>> with ops.Session(record=True) as s:  # doctest: +SKIP
        ...     w = s.tensor(rng.standard_normal((4, 2), dtype=np.float32), requires_grad=True)
        ...     opt = s.optimizer("adam", lr=1e-3)
        ...     s.save_state("state.ckpt", [w], optimizer=opt, seed=0, epoch=3, step=120)
        """
        return _SESSION_CALL(self, "save_state", (path, params, optimizer, seed, epoch, step))

    def load_state(self, path, optimizer=None, requires_grad=True):
        """Load a file written by :meth:`save_state`.

        The parameters become new tensors of this session (trainable when
        ``requires_grad`` and the session records). With ``optimizer``, the
        saved optimizer state is written into that optimizer, so its next
        :meth:`step` continues exactly; create it with the same settings as
        the one that was saved.

        Parameters
        ----------
        path : str or path-like
            A file written by :meth:`save_state`.
        optimizer : optimizer handle or None, default None
            The optimizer that continues the training.
        requires_grad : bool, default True
            Make the loaded parameters trainable (recording sessions).

        Returns
        -------
        dict
            ``params`` (the new handles, in the saved order), ``seed``,
            ``epoch`` and ``step``.

        Examples
        --------
        >>> from mojolearn import ops
        >>> with ops.Session(record=True) as s:  # doctest: +SKIP
        ...     opt = s.optimizer("adam", lr=1e-3)
        ...     state = s.load_state("state.ckpt", optimizer=opt)
        ...     (w,) = state["params"]
        """
        return _SESSION_CALL(self, "load_state", (path, optimizer, requires_grad))
    def load_weights(self, path, names, *, source=None):
        """Load named tensors from a safetensors checkpoint (or a PyTorch
        state_dict) into tensors of this session.

        Each tensor in ``names`` must have been made with :meth:`tensor`;
        its values are replaced in place, so the handle, its
        ``requires_grad`` and its optimizer state stay. float16, bfloat16,
        float32 and float64 sources are converted to float32 on the device
        (float16 and bfloat16 exactly, float64 rounded to the nearest
        float32).

        Parameters
        ----------
        path : str, path-like or mapping
            The path of a ``.safetensors`` file or of a checkpoint directory
            (``model.safetensors``, or ``model.safetensors.index.json`` and
            its shards), or a mapping of names to tensors such as
            ``module.state_dict()``.
        names : list of tuple
            ``(handle, name)`` pairs: tensor ``name`` of the source goes
            into tensor ``handle``, which has the source's shape (size-1
            axes aside: a ``(n,)`` bias fills a ``(1, n)`` tensor).
            ``(handle, name, "transpose")`` loads a 2-D ``(a, b)`` source
            into an ``(b, a)`` tensor, for example a PyTorch linear weight
            ``(out_features, in_features)`` into the ``(inputs, outputs)``
            weight :meth:`linear` takes.
        source : {'torch', 'safetensors'} or None, default None
            None takes ``'safetensors'`` for a path and ``'torch'`` for a
            mapping.

        Returns
        -------
        list of int
            The handles, in the order given.

        Examples
        --------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> rng = np.random.default_rng(0)
        >>> state = {"fc.weight": rng.standard_normal((2, 4), dtype=np.float32),
        ...          "fc.bias": np.zeros(2, dtype=np.float32)}
        >>> with ops.Session() as s:
        ...     w = s.tensor(np.zeros((4, 2), dtype=np.float32))
        ...     b = s.tensor(np.zeros((1, 2), dtype=np.float32))
        ...     _ = s.load_weights(state, [(w, "fc.weight", "transpose"), (b, "fc.bias")])
        ...     x = s.tensor(rng.standard_normal((8, 4), dtype=np.float32))
        ...     probs = s.numpy(s.linear(x, w, b, activation="softmax"))
        """
        return _SESSION_CALL(self, "load_weights", (path, names, source))

    def zero_grad(self):
        """Clear the gradient of every tensor made with ``requires_grad=True``.

        The next ``backward(loss, accumulate=True)`` then starts each
        gradient from zero. Use it to sum the gradients of several losses
        before one :meth:`step`; a plain :meth:`backward` already replaces
        the previous gradients.
        """
        return _SESSION_CALL(self, "zero_grad", ())

    # ------------------------------------------------------------ optimizers
    def optimizer(self, kind="adam", lr=1e-3, *, momentum=0.0, nesterov=False, beta1=0.9, beta2=0.999,
                  eps=1e-8, weight_decay=0.0, schedule="constant", step_size=1, gamma=0.1,
                  alpha=0.99, centered=False, lr_decay=0.0, initial_accumulator_value=0.0,
                  clip_grad_norm=None, clip_grad_value=None):
        """Create an optimizer for :meth:`step`; returns its integer handle.

        Parameters
        ----------
        kind : {'sgd', 'adam', 'adamw'}, default 'adam'
            The update rule, as in PyTorch's ``torch.optim``.
        lr : float, default 1e-3
            Learning rate (> 0).
        momentum : float, default 0.0
            Momentum of ``'sgd'``, in ``[0, 1)``.
        nesterov : bool, default False
            Nesterov momentum for ``'sgd'`` (needs ``momentum > 0``).
        beta1, beta2, eps : float
            Moment decays and denominator term of ``'adam'`` and ``'adamw'``.
        weight_decay : float, default 0.0
            L2 penalty added to the gradient (``'sgd'``, ``'adam'``) or
            decoupled decay (``'adamw'``).
        schedule : {'constant', 'step', 'exponential'}, default 'constant'
            Learning-rate schedule over epochs: ``'step'`` multiplies the
            rate by ``gamma`` every ``step_size`` epochs, ``'exponential'``
            by ``gamma`` every epoch. Advance it with :meth:`scheduler_step`.
        step_size : int, default 1
            Epochs per decay of the ``'step'`` schedule.
        gamma : float, default 0.1
            Decay factor of the ``'step'`` and ``'exponential'`` schedules.

        The options mean what they mean in :meth:`mojolearn.Sequential.compile`,
        and the update is the one :meth:`mojolearn.Sequential.fit` runs:
        the same model, data, starting weights and options give the same
        weights, bit for bit.

        Example
        -------
        >>> with ops.Session(record=True) as s:
        ...     opt = s.optimizer("sgd", lr=0.1, momentum=0.9, nesterov=True)
        """
        return _SESSION_CALL(self, "optimizer", (kind, lr, momentum, nesterov, beta1, beta2, eps, weight_decay, schedule, step_size, gamma,
                                                 alpha, centered, lr_decay, initial_accumulator_value,
                                                 clip_grad_norm, clip_grad_value))

    def step(self, optimizer, params):
        """Update the parameters in place from the last :meth:`backward`.

        ``params`` lists tensors made with ``requires_grad=True`` (or is one
        such handle). Each is updated on the device by ``optimizer``; its
        optimizer state (momentum or moment estimates and the step count)
        stays on the device in the session, separately for every parameter.
        Nothing is read back. Call :meth:`reset` before recording the next
        forward pass.
        """
        return _SESSION_CALL(self, "step", (optimizer, params))

    def scheduler_step(self, optimizer):
        """Advance ``optimizer``'s learning-rate schedule by one epoch."""
        return _SESSION_CALL(self, "scheduler_step", (optimizer,))

    def learning_rate(self, optimizer):
        """``optimizer``'s current learning rate, as a float."""
        return _SESSION_CALL(self, "learning_rate", (optimizer,))

    def optimizer_state(self, optimizer, param):
        """The optimizer's state for one parameter, as a dict.

        ``'step'`` is the number of updates applied to ``param``. ``'adam'``
        and ``'adamw'`` add ``'beta1_power'`` and ``'beta2_power'`` (the
        bias-correction products) and the tensor handles ``'exp_avg'`` and
        ``'exp_avg_sq'``; ``'sgd'`` with momentum adds
        ``'momentum_buffer'``. The tensors are copies, valid until
        :meth:`reset`: read them with :meth:`numpy` to save a checkpoint,
        and restore it with :meth:`load_optimizer_state`.
        """
        return _SESSION_CALL(self, "optimizer_state", (optimizer, param))

    def load_optimizer_state(self, optimizer, param, state):
        """Restore the state :meth:`optimizer_state` returned.

        ``state`` holds the same keys, with each buffer a tensor handle of
        ``param``'s shape (for example ``s.tensor(saved_array)``). The
        values are copied on the device; the next :meth:`step` continues
        exactly where the saved run stopped.
        """
        return _SESSION_CALL(self, "load_optimizer_state", (optimizer, param, state))

    # nn-blocks-qkv begin
    def attention(self, q, k, v, mask=None, causal=False, scale=None):
        """Scaled dot-product attention over your own queries, keys and values.

        Computes ``softmax(scale * q @ k^T + mask) @ v`` with the argument
        meanings of PyTorch's ``torch.nn.functional.scaled_dot_product_attention``:
        ``q`` is ``(batch, heads, Lq, d)``, ``k`` is ``(batch, kv_heads, Lk, d)``
        and ``v`` is ``(batch, kv_heads, Lk, dv)``; the result is
        ``(batch, heads, Lq, dv)``. Inputs without the heads axis,
        ``(batch, L, features)``, give ``(batch, Lq, dv)``. ``Lq`` and ``Lk``
        may differ (cross-attention: queries from one sequence, keys and
        values from another).

        Grouped heads: ``heads`` may be a multiple of ``kv_heads``; query head
        ``h`` attends with key/value head ``h // (heads // kv_heads)``, as
        PyTorch's ``enable_gqa=True``. The keys and values are never copied
        per group.

        Parameters
        ----------
        q, k, v : int
            Tensor handles of the shapes above.
        mask : int or None, default None
            A tensor that broadcasts to the scores ``(batch, heads, Lq, Lk)``
            (aligned on the right, as NumPy broadcasts). As in PyTorch, its
            kind decides how it is read: a tensor made with :meth:`ids` is a
            boolean mask, where a nonzero value takes part in attention and a
            zero is left out (pass ``s.ids(mask.astype(np.int8))`` for a
            boolean array); a float tensor made with :meth:`tensor` is added
            to the scaled scores, and ``-inf`` there leaves the position out.
            A float mask made with ``requires_grad=True`` receives its
            gradient (summed over the axes it broadcasts along), as in
            PyTorch; a boolean mask takes none.
        causal : bool, default False
            Query ``i`` attends to keys ``0 .. i`` only (PyTorch's
            ``is_causal``, the lower triangle aligned at the top left when
            ``Lq`` and ``Lk`` differ). It cannot be combined with ``mask``;
            put the causal pattern into the mask instead.
        scale : float or None, default None
            The factor on ``q @ k^T``; None means ``1 / sqrt(d)``.

        Returns
        -------
        int
            The handle of the attention output.

        A query whose every key is left out (by the mask or by ``causal``)
        gets an output row of zeros and passes zero gradient back; PyTorch
        returns NaN for such a row. In a recording session the gradients
        flow to ``q``, ``k`` and ``v`` through :meth:`backward`, :meth:`vjp`
        and :meth:`Program.fit`. The softmax sums each row in one fixed
        order, so the result has the same bits on every device. The call can
        be captured into a :class:`Program` like any other operation, the
        mask included (as an input, or as a fixed tensor of the program).

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> rng = np.random.default_rng(0)
        >>> with ops.Session(record=True) as s:
        ...     q = s.tensor(rng.standard_normal((2, 4, 5, 8), dtype=np.float32), requires_grad=True)
        ...     k = s.tensor(rng.standard_normal((2, 2, 7, 8), dtype=np.float32), requires_grad=True)
        ...     v = s.tensor(rng.standard_normal((2, 2, 7, 8), dtype=np.float32), requires_grad=True)
        ...     keep = np.ones((2, 1, 1, 7), dtype=np.int8)
        ...     keep[1, ..., 5:] = 0                       # the second sequence has 5 keys
        ...     out = s.attention(q, k, v, mask=s.ids(keep))
        ...     s.backward(s.sum(out))
        ...     dq, dk, dv = s.grad(q), s.grad(k), s.grad(v)
        """
        return _SESSION_CALL(self, "attention", (q, k, v, mask, causal, scale))
    # nn-blocks-qkv end
    # nn-blocks-pg begin: optimizer parameter groups (autograd/nn_pg.mojo)
    def param_group_optimizer(self, param_groups, kind="adam", lr=1e-3, *, momentum=0.0, nesterov=False,
                              beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, schedule="constant",
                              step_size=1, gamma=0.1, alpha=0.99, centered=False, lr_decay=0.0,
                              initial_accumulator_value=0.0, clip_grad_norm=None, clip_grad_value=None):
        """Create an optimizer with parameter groups for :meth:`step`; returns its integer handle.

        As ``torch.optim`` with a list of parameter groups: each group is a
        dict with ``'params'`` (the tensors of the group, made with
        ``requires_grad=True``) and, optionally, its own options, which
        override the optimizer-wide ones given as keywords. A typical use is
        a new head at a higher learning rate than a pretrained backbone, or
        biases without weight decay.

        Parameters
        ----------
        param_groups : list of dict
            One dict per group. Keys: ``'params'`` and, for each kind,
            ``'lr'``, ``'weight_decay'`` and ``'sgd'``: ``'momentum'``,
            ``'nesterov'``, ``'dampening'``; ``'adam'``, ``'adamw'``,
            ``'adamax'``, ``'nadam'``: ``'betas'`` (or ``'beta1'`` and
            ``'beta2'``), ``'eps'``; ``'lion'``: ``'betas'``; ``'rmsprop'``:
            ``'alpha'``, ``'eps'``, ``'momentum'``, ``'centered'``;
            ``'adagrad'``: ``'eps'``, ``'lr_decay'``,
            ``'initial_accumulator_value'``. A parameter belongs to one group.
        kind, lr, momentum, nesterov, beta1, beta2, eps, weight_decay, alpha, centered, lr_decay, initial_accumulator_value
            The defaults of every group, as in :meth:`optimizer`.
        schedule, step_size, gamma
            One learning-rate schedule for the optimizer; it scales every
            group's rate. Advance it with :meth:`scheduler_step`.
        clip_grad_norm : float or None, default None
            Clip by the norm of ALL the gradients of every group that one
            :meth:`step` updates (one norm, one coefficient for every group,
            as ``torch.nn.utils.clip_grad_norm_`` over all parameters).
        clip_grad_value : float or None, default None
            Clamp every gradient to ``[-clip_grad_value, clip_grad_value]``.

        Each group's update is the one :meth:`optimizer` with that group's
        options gives, bit for bit. :meth:`optimizer_state` and
        :meth:`load_optimizer_state` work per parameter as for any optimizer;
        :meth:`optimizer_state_dict` saves every group at once.

        Example
        -------
        >>> with ops.Session(record=True) as s:
        ...     body = s.tensor(np.zeros((4, 8), dtype=np.float32), requires_grad=True)
        ...     head = s.tensor(np.zeros((8, 1), dtype=np.float32), requires_grad=True)
        ...     bias = s.tensor(np.zeros((1, 1), dtype=np.float32), requires_grad=True)
        ...     opt = s.param_group_optimizer(
        ...         [{"params": [body], "lr": 1e-4},
        ...          {"params": [head], "lr": 1e-2},
        ...          {"params": [bias], "lr": 1e-2, "weight_decay": 0.0}],
        ...         "adamw", weight_decay=0.01, clip_grad_norm=1.0)
        """
        return _SESSION_CALL(self, "param_group_optimizer", (kind, lr, momentum, nesterov, beta1, beta2, eps,
                                                             weight_decay, schedule, step_size, gamma, alpha,
                                                             centered, lr_decay, initial_accumulator_value,
                                                             clip_grad_norm, clip_grad_value, param_groups))

    def learning_rates(self, optimizer):
        """Every parameter group's current learning rate, as a list of floats
        (an optimizer made by :meth:`param_group_optimizer`)."""
        return _SESSION_CALL(self, "learning_rates", (optimizer,))

    def optimizer_state_dict(self, optimizer):
        """The whole state of an optimizer with parameter groups, as a dict.

        ``torch.optim``'s layout: ``'state'`` maps each parameter's index
        (its position across the groups, in group order) to the dict
        :meth:`optimizer_state` returns for it, and ``'param_groups'`` lists
        each group's options with ``'params'`` holding those indices;
        ``'epoch'`` is the schedule's epoch. The state tensors are copies,
        valid until :meth:`reset`: read them with :meth:`numpy` to save a
        checkpoint.
        """
        return _SESSION_CALL(self, "optimizer_state_dict", (optimizer,))

    def load_optimizer_state_dict(self, optimizer, state_dict):
        """Restore what :meth:`optimizer_state_dict` returned, into an
        optimizer built with the same groups (the same number of groups and
        of parameters in each; state tensors as handles of this session).
        Each group's options are taken from the dict, every parameter's
        state is copied on the device, and the next :meth:`step` continues
        exactly where the saved run stopped."""
        return _SESSION_CALL(self, "load_optimizer_state_dict", (optimizer, state_dict))
    # nn-blocks-pg end

    # nn-blocks-scatter begin
    # ------------------------------------------------------------ indexed writes and grouped reductions
    def scatter_add(self, x, dim, index, src):
        """``x`` with every value of ``src`` added at the position ``index`` names along ``dim``, as
        ``torch.Tensor.scatter_add``.

        For a 2-D ``x`` and ``dim=0`` the result is ``x`` with ``out[index[i, j], j] += src[i, j]`` for
        every ``(i, j)``; any rank and any ``dim`` work the same way. ``index`` is an integer tensor made
        with :meth:`ids`, of ``src``'s shape, each value in ``[0, x.shape[dim])``; ``src`` has ``x``'s size
        on every dimension except ``dim``. The result has ``x``'s shape.

        An index may repeat: the values that land on one position are added to ``x``'s value one after
        another in ascending position in ``src``, so the result is the same bits whatever the hardware.
        A position no index names keeps ``x``'s value.

        In a recording session the gradient flows to ``x`` (unchanged) and to ``src`` (the gradient at
        the position each value was added to); ``index`` takes none.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.zeros((3, 2), dtype=np.float32))
        ...     src = s.tensor(np.ones((4, 2), dtype=np.float32))
        ...     index = s.ids(np.array([[0, 1], [2, 1], [0, 0], [2, 1]]))
        ...     s.numpy(s.scatter_add(x, 0, index, src))
        array([[2., 1.],
               [0., 3.],
               [2., 0.]], dtype=float32)
        """
        return _SESSION_CALL(self, "scatter_add", (x, dim, index, src))

    def segment_sum(self, data, segment_ids, num_segments):
        """The rows of ``data`` added up by segment: row ``s`` of the result is the sum of the rows ``r``
        of ``data`` with ``segment_ids[r] == s``.

        ``data`` is ``(n, ...)``; ``segment_ids`` is an integer tensor made with :meth:`ids` holding one
        id per row of ``data``, each in ``[0, num_segments)``, in any order (as
        ``tf.math.unsorted_segment_sum``); the result is ``(num_segments, ...)``. A segment no row names
        is 0. The rows of a segment are added in ascending row order, so the result is the same bits
        whatever the hardware. The gradient of ``data`` is the gradient of each row's segment.

        This is the aggregation of a graph neural network (sum the messages of each edge into its target
        node), of a bag of embeddings (sum the vectors of each bag) and of pooling by group.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     data = s.tensor(np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32))
        ...     ids = s.ids(np.array([2, 0, 2]))
        ...     s.numpy(s.segment_sum(data, ids, num_segments=3))
        array([[3., 4.],
               [0., 0.],
               [6., 8.]], dtype=float32)
        """
        return _SESSION_CALL(self, "segment_sum", (data, segment_ids, num_segments))

    def segment_mean(self, data, segment_ids, num_segments):
        """The rows of ``data`` averaged by segment: :meth:`segment_sum` divided by the number of rows in
        each segment.

        Arguments as :meth:`segment_sum`. A segment no row names is 0 (the sum divided by
        ``max(count, 1)``). The gradient of a row is its segment's gradient divided by the segment's row
        count.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     data = s.tensor(np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32))
        ...     ids = s.ids(np.array([2, 0, 2]))
        ...     s.numpy(s.segment_mean(data, ids, num_segments=3))
        array([[3., 4.],
               [0., 0.],
               [3., 4.]], dtype=float32)
        """
        return _SESSION_CALL(self, "segment_mean", (data, segment_ids, num_segments))

    def segment_max(self, data, segment_ids, num_segments):
        """The largest value of each column within each segment of ``data``'s rows.

        Arguments as :meth:`segment_sum`. A segment no row names is 0 (as ``torch_scatter.scatter_max``,
        so the result stays finite). A NaN in a segment makes that value NaN. In a recording session the
        gradient of each result value goes to the row that holds the maximum; when several rows hold it,
        to the first of them (the lowest row index); the other rows get 0.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     data = s.tensor(np.array([[1, 8], [3, 4], [5, 6]], dtype=np.float32))
        ...     ids = s.ids(np.array([2, 0, 2]))
        ...     s.numpy(s.segment_max(data, ids, num_segments=3))
        array([[3., 4.],
               [0., 0.],
               [5., 8.]], dtype=float32)
        """
        return _SESSION_CALL(self, "segment_max", (data, segment_ids, num_segments))
    # nn-blocks-scatter end

    # nn-blocks-cbw begin ---------------------------------------- user-defined backward rules
    def custom_op(self, forward, backward, *, saved=(), outputs=None):
        """Give a captured operation your own backward rule; returns its handle.

        ``forward`` computes the operation's outputs from its inputs, and
        ``backward`` computes the gradient of each input from the saved
        tensors and the incoming gradient of each output: a vector-Jacobian
        product, like ``torch.autograd.Function``'s ``forward`` and
        ``backward``. Both are :class:`Program` objects captured from an
        inference session with the operations of this module. They are
        checked against each other here, once: the counts, shapes and kinds
        of the inputs, outputs, saved tensors and gradients must agree, and a
        mismatch raises ``ValueError`` naming it.

        Call the operation with :meth:`custom`. In a recording session,
        :meth:`backward` runs ``backward`` on the device with the gradient
        that reaches each output from the rest of the model (for
        ``loss = 3 * sum(f(x))`` that gradient is 3, not 1), and adds each
        gradient it returns to the input's other contributions, so an input
        used along several paths receives all of them. The same holds in
        :meth:`Program.fit` for a program captured with the operation, and a
        saved program keeps both graphs.

        Parameters
        ----------
        forward : Program
            ``(x_0, ..., x_{n-1}) -> (y_0, ..., y_{m-1}, extra, ...)``: the
            operation's outputs, then any further tensors the backward needs.
        backward : Program
            ``(saved_0, ..., grad_y_0, ..., grad_y_{m-1}) -> (grad_x, ...)``:
            the saved tensors, then the incoming gradient of each output (of
            that output's shape); it returns one gradient per float input of
            ``forward``, in input order, each of its input's shape (an input
            made with :meth:`ids` takes no gradient).
        saved : sequence of int, default ()
            Indices into ``forward``'s outputs: the tensors ``backward``
            receives first, in this order. They stay on the device from the
            forward to the backward.
        outputs : int or None, default None
            How many leading outputs of ``forward`` the operation returns;
            None returns every output. Each later output must be saved.

        Returns
        -------
        int
            The operation's handle, for :meth:`custom`.

        The first version has these limits. Both programs are built from the
        operations of this module (a new device kernel needs a compiled Mojo
        extension). Neither may read a tensor of its session as a parameter:
        capture every tensor it reads as an input (a learnable weight then
        gets its gradient from ``backward``) and make constants with
        :meth:`full`. The rule is first order: a second derivative through
        it (``backward(..., create_graph=True)``, :meth:`hvp`, :meth:`jvp`)
        is refused.

        Use it for a gradient that differs from the forward's: a
        straight-through estimator, gradient reversal, a clipped gradient, or
        a numerically stable gradient of a custom activation.

        Check a rule with :func:`gradcheck` before training with it.

        Example
        -------
        ``MyTanh``: forward ``y = tanh(x)``, saving ``y``; backward
        ``grad_y * (1 - y * y)``.

        >>> import numpy as np
        >>> from mojolearn import ops
        >>> zeros = np.zeros((4, 3), np.float32)
        >>> with ops.Session() as cap:
        ...     x = cap.tensor(zeros)
        ...     forward = cap.capture(inputs=[x], outputs=[cap.tanh(x)])
        ...     y, grad_y = cap.tensor(zeros), cap.tensor(zeros)
        ...     one = cap.full((1, 1), 1.0)
        ...     dx = cap.mul(grad_y, cap.sub(one, cap.mul(y, y)))
        ...     backward = cap.capture(inputs=[y, grad_y], outputs=[dx])
        ...     with ops.Session(record=True) as s:
        ...         my_tanh = s.custom_op(forward, backward, saved=[0])
        ...         w = s.tensor(np.ones((4, 3), np.float32), requires_grad=True)
        ...         loss = s.scale(s.sum(s.custom(my_tanh, w)), 3.0)
        ...         s.backward(loss)
        ...         grad_w = s.grad(w)
        """
        return _SESSION_CALL(self, "custom_op", (forward, backward, saved, outputs))

    def custom(self, op, *inputs):
        """Call the operation :meth:`custom_op` returned on tensor handles.

        ``inputs`` are in the order of the forward program's inputs, each of
        its captured rank. Returns the handle of the output, or a tuple of
        handles when the operation returns several. In an inference session
        :meth:`capture` keeps the call like any other operation.

        Example
        -------
        >>> y = s.custom(my_tanh, w)  # doctest: +SKIP
        """
        return _SESSION_CALL(self, "custom", (op, inputs))
    # nn-blocks-cbw end

    # session-ops-resize begin ------------------------------- resampling and rearranging
    def interpolate(self, x, size=None, scale_factor=None, mode="nearest", align_corners=None,
                    recompute_scale_factor=None, antialias=False):
        """``x`` resampled to a new length or height and width, as
        ``torch.nn.functional.interpolate``.

        ``x`` is ``(N, C, L)`` or ``(N, C, H, W)``. Give exactly one of
        ``size`` (the output length, or height and width: one integer for
        every spatial axis or one per axis) and ``scale_factor`` (one number
        or one per axis; the output size is ``floor(input_size *
        scale_factor)``). ``mode`` is ``'nearest'``, ``'linear'`` (for
        ``(N, C, L)``) or ``'bilinear'`` (for ``(N, C, H, W)``).
        ``align_corners`` (``'linear'`` and ``'bilinear'`` only, ``False`` by
        default) maps the corner samples of input and output onto each
        other. With a ``scale_factor`` the source positions use that factor,
        unless ``recompute_scale_factor=True``, which uses the input and
        output sizes instead.

        In a recording session the gradient flows back to ``x``: each output
        value's gradient is added to the input values it was read from.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.array([[[[1, 2], [3, 4]]]], dtype=np.float32))
        ...     s.numpy(s.interpolate(x, scale_factor=2))
        array([[[[1., 1., 2., 2.],
                 [1., 1., 2., 2.],
                 [3., 3., 4., 4.],
                 [3., 3., 4., 4.]]]], dtype=float32)
        """
        return _SESSION_CALL(self, "interpolate", (x, size, scale_factor, mode, align_corners,
                                                   recompute_scale_factor, antialias))

    def pixel_shuffle(self, x, upscale_factor):
        """``x`` of shape ``(N, C * r * r, H, W)`` rearranged to
        ``(N, C, H * r, W * r)`` with ``r = upscale_factor``, as
        ``torch.nn.functional.pixel_shuffle``:
        ``out[n, c, h * r + i, w * r + j] = x[n, c * r * r + i * r + j, h, w]``.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.arange(4, dtype=np.float32).reshape(1, 4, 1, 1))
        ...     s.numpy(s.pixel_shuffle(x, 2))
        array([[[[0., 1.],
                 [2., 3.]]]], dtype=float32)
        """
        return _SESSION_CALL(self, "pixel_shuffle", (x, upscale_factor))

    def pixel_unshuffle(self, x, downscale_factor):
        """The inverse of :meth:`pixel_shuffle`: ``x`` of shape
        ``(N, C, H * r, W * r)`` rearranged to ``(N, C * r * r, H, W)`` with
        ``r = downscale_factor``, as ``torch.nn.functional.pixel_unshuffle``.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.arange(4, dtype=np.float32).reshape(1, 1, 2, 2))
        ...     s.numpy(s.pixel_unshuffle(x, 2)).ravel()
        array([0., 1., 2., 3.], dtype=float32)
        """
        return _SESSION_CALL(self, "pixel_unshuffle", (x, downscale_factor))
    # session-ops-resize end
    # session-ops-conv begin ------------------------------------ Sequential's convolutions
    def conv1d(self, x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        """A 1-D convolution (cross-correlation) of ``x``, as ``torch.nn.functional.conv1d``.

        ``x`` is ``(N, C, L)``, ``weight`` ``(out_channels, C // groups, k)``
        and ``bias`` an optional tensor of ``out_channels`` values. The
        input is padded with ``padding`` zeros at both ends, the kernel
        moves ``stride`` positions at a time and its taps are ``dilation``
        positions apart; ``padding`` may also be ``'valid'`` or ``'same'``
        (stride 1 and ``dilation * (k - 1)`` even). The result is
        ``(N, out_channels, L_out)`` with
        ``L_out = (L + 2 * padding - dilation * (k - 1) - 1) // stride + 1``.
        With ``groups`` greater than 1 each block of outputs sees only its
        block of input channels. The values and gradients are those of
        :class:`Sequential`'s ``conv1d`` layer.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session(record=True) as s:
        ...     x = s.tensor(np.ones((2, 3, 8), np.float32))
        ...     w = s.tensor(np.full((4, 3, 3), 0.1, np.float32), requires_grad=True)
        ...     y = s.conv1d(x, w, padding=2, dilation=2)
        ...     s.backward(s.sum(y))
        ...     s.shape(y)
        (2, 4, 8)
        """
        return _SESSION_CALL(self, "conv1d", (x, weight, bias, stride, padding, dilation, groups))

    def conv3d(self, x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        """A 3-D convolution (cross-correlation) of ``x``, as ``torch.nn.functional.conv3d``.

        ``x`` is ``(N, C, D, H, W)``, ``weight`` ``(out_channels, C // groups,
        kd, kh, kw)`` and ``bias`` an optional tensor of ``out_channels``
        values. ``stride``, ``padding`` and ``dilation`` are an integer or a
        triple ``(depth, height, width)``; ``padding`` may also be
        ``'valid'`` or ``'same'`` (stride 1 and ``dilation * (k - 1)`` even
        on each axis). The result is ``(N, out_channels, D_out, H_out,
        W_out)`` with ``D_out = (D + 2 * padding - dilation * (kd - 1) - 1)
        // stride + 1`` and the others likewise. The values and gradients
        are those of :class:`Sequential`'s ``conv3d`` layer.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session(record=True) as s:
        ...     x = s.tensor(np.ones((1, 2, 4, 6, 6), np.float32))
        ...     w = s.tensor(np.full((3, 2, 3, 3, 3), 0.05, np.float32), requires_grad=True)
        ...     y = s.conv3d(x, w, stride=(1, 2, 2), padding=1)
        ...     s.backward(s.sum(y))
        ...     s.shape(y)
        (1, 3, 4, 3, 3)
        """
        return _SESSION_CALL(self, "conv3d", (x, weight, bias, stride, padding, dilation, groups))

    def conv_transpose1d(self, x, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1,
                         dilation=1):
        """A 1-D transposed convolution of ``x``, as ``torch.nn.functional.conv_transpose1d``.

        ``x`` is ``(N, C_in, L)``, ``weight`` ``(C_in, C_out // groups, k)``
        and ``bias`` an optional tensor of ``C_out`` values. The result is
        ``(N, C_out, L_out)`` with
        ``L_out = (L - 1) * stride - 2 * padding + dilation * (k - 1) + output_padding + 1``:
        the gradient of ``conv1d`` with the same weight, stride, padding and
        dilation with respect to its input, plus the bias. It is the usual
        learned upsampling of a decoder. ``output_padding`` must be smaller
        than ``stride``. The values and gradients are those of
        :class:`Sequential`'s ``conv_transpose1d`` layer.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session(record=True) as s:
        ...     x = s.tensor(np.ones((2, 4, 5), np.float32))
        ...     w = s.tensor(np.full((4, 2, 3), 0.1, np.float32), requires_grad=True)
        ...     y = s.conv_transpose1d(x, w, stride=2, padding=1, output_padding=1)
        ...     s.backward(s.sum(y))
        ...     s.shape(y)
        (2, 2, 10)
        """
        return _SESSION_CALL(self, "conv_transpose1d",
                             (x, weight, bias, stride, padding, output_padding, groups, dilation))

    def conv_transpose2d(self, x, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1,
                         dilation=1):
        """A 2-D transposed convolution of ``x``, as ``torch.nn.functional.conv_transpose2d``.

        ``x`` is ``(N, C_in, H, W)``, ``weight`` ``(C_in, C_out // groups,
        kh, kw)`` and ``bias`` an optional tensor of ``C_out`` values.
        ``stride``, ``padding``, ``output_padding`` and ``dilation`` are an
        integer or a pair ``(height, width)``. The result is ``(N, C_out,
        H_out, W_out)`` with ``H_out = (H - 1) * stride - 2 * padding +
        dilation * (kh - 1) + output_padding + 1`` and ``W_out`` likewise:
        the gradient of ``conv2d`` with the same weight, stride, padding and
        dilation with respect to its input, plus the bias. ``output_padding``
        must be smaller than ``stride`` on each axis. The values and
        gradients are those of :class:`Sequential`'s ``conv_transpose2d``
        layer.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session(record=True) as s:
        ...     x = s.tensor(np.ones((1, 4, 3, 3), np.float32))
        ...     w = s.tensor(np.full((4, 2, 2, 2), 0.1, np.float32), requires_grad=True)
        ...     y = s.conv_transpose2d(x, w, stride=2)
        ...     s.backward(s.sum(y))
        ...     s.shape(y)
        (1, 2, 6, 6)
        """
        return _SESSION_CALL(self, "conv_transpose2d",
                             (x, weight, bias, stride, padding, output_padding, groups, dilation))

    def conv_transpose3d(self, x, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1,
                         dilation=1):
        """A 3-D transposed convolution of ``x``, as ``torch.nn.functional.conv_transpose3d``.

        ``x`` is ``(N, C_in, D, H, W)``, ``weight`` ``(C_in, C_out // groups,
        kd, kh, kw)`` and ``bias`` an optional tensor of ``C_out`` values.
        ``stride``, ``padding``, ``output_padding`` and ``dilation`` are an
        integer or a triple ``(depth, height, width)``. The result is
        ``(N, C_out, D_out, H_out, W_out)`` with ``D_out = (D - 1) * stride -
        2 * padding + dilation * (kd - 1) + output_padding + 1`` and the
        others likewise: the gradient of ``conv3d`` with the same weight,
        stride, padding and dilation with respect to its input, plus the
        bias. ``output_padding`` must be smaller than ``stride`` on each
        axis. The values and gradients are those of :class:`Sequential`'s
        ``conv_transpose3d`` layer.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session(record=True) as s:
        ...     x = s.tensor(np.ones((1, 4, 2, 3, 3), np.float32))
        ...     w = s.tensor(np.full((4, 2, 2, 2, 2), 0.1, np.float32), requires_grad=True)
        ...     y = s.conv_transpose3d(x, w, stride=2)
        ...     s.backward(s.sum(y))
        ...     s.shape(y)
        (1, 2, 4, 6, 6)
        """
        return _SESSION_CALL(self, "conv_transpose3d",
                             (x, weight, bias, stride, padding, output_padding, groups, dilation))
    # session-ops-conv end
    # session-ops-pool begin ------------------------------------------ 1-D and 3-D pools, adaptive pools
    def max_pool1d(self, x, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False,
                   return_indices=False):
        """The largest value of each window of an ``(N, C, L)`` tensor, as
        ``torch.nn.functional.max_pool1d``.

        Windows of ``kernel_size`` positions (taps ``dilation`` apart) start
        ``stride`` positions apart (by default ``kernel_size``). ``padding``
        positions are added at both ends (at most half of the window) and are
        never chosen. ``ceil_mode=True`` rounds the output length up, keeping
        a last window that starts inside the input. A NaN in a window wins,
        and of tied values the first receives the gradient.
        ``return_indices`` must be False.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.arange(6, dtype=np.float32).reshape(1, 1, 6))
        ...     s.numpy(s.max_pool1d(x, 2))
        array([[[1., 3., 5.]]], dtype=float32)
        """
        return _SESSION_CALL(self, "max_pool1d", (x, kernel_size, stride, padding, dilation, ceil_mode,
                                                  return_indices))

    def avg_pool1d(self, x, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True):
        """The mean of each window of an ``(N, C, L)`` tensor, as
        ``torch.nn.functional.avg_pool1d``.

        Windows of ``kernel_size`` positions start ``stride`` positions apart
        (by default ``kernel_size``), with ``padding`` zeros at both ends (at
        most half of the window). Each window's sum is divided by its length
        clipped to the padded input, counting the padding when
        ``count_include_pad`` is True and only the input positions otherwise.
        ``ceil_mode=True`` rounds the output length up.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.arange(6, dtype=np.float32).reshape(1, 1, 6))
        ...     s.numpy(s.avg_pool1d(x, 2))
        array([[[0.5, 2.5, 4.5]]], dtype=float32)
        """
        return _SESSION_CALL(self, "avg_pool1d", (x, kernel_size, stride, padding, ceil_mode, count_include_pad))

    def max_pool3d(self, x, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False,
                   return_indices=False):
        """The largest value of each window of an ``(N, C, D, H, W)`` tensor,
        as ``torch.nn.functional.max_pool3d``.

        ``kernel_size``, ``stride`` (by default ``kernel_size``), ``padding``
        and ``dilation`` are an integer for all three axes or a ``(depth,
        height, width)`` triple. Padded positions are never chosen;
        ``padding`` is at most half of the window. ``ceil_mode=True`` rounds
        the output sizes up. A NaN in a window wins, and of tied values the
        first in (depth, height, width) order receives the gradient.
        ``return_indices`` must be False.

        Example::

            y = s.max_pool3d(x, (1, 2, 2))
        """
        return _SESSION_CALL(self, "max_pool3d", (x, kernel_size, stride, padding, dilation, ceil_mode,
                                                  return_indices))

    def avg_pool3d(self, x, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True,
                   divisor_override=None):
        """The mean of each window of an ``(N, C, D, H, W)`` tensor, as
        ``torch.nn.functional.avg_pool3d``.

        ``kernel_size``, ``stride`` (by default ``kernel_size``) and
        ``padding`` are an integer for all three axes or a ``(depth, height,
        width)`` triple; the zero padding is at most half of the window. Each
        window's sum is divided by its size clipped to the padded input,
        counting the padding when ``count_include_pad`` is True and only the
        input positions otherwise; ``divisor_override``, when given, divides
        every window instead. ``ceil_mode=True`` rounds the output sizes up.

        Example::

            y = s.avg_pool3d(x, 2, padding=1, count_include_pad=False)
        """
        return _SESSION_CALL(self, "avg_pool3d", (x, kernel_size, stride, padding, ceil_mode, count_include_pad,
                                                  divisor_override))

    def adaptive_avg_pool1d(self, x, output_size):
        """The mean of ``output_size`` windows spread over the length of an
        ``(N, C, L)`` tensor, as ``torch.nn.functional.adaptive_avg_pool1d``.

        Output ``i`` is the mean of positions ``floor(i L / output_size)`` up
        to ``ceil((i + 1) L / output_size)``; any ``output_size`` of 1 or
        more works. ``adaptive_avg_pool1d(x, 1)`` is the global average.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.arange(6, dtype=np.float32).reshape(1, 1, 6))
        ...     s.numpy(s.adaptive_avg_pool1d(x, 3))
        array([[[0.5, 2.5, 4.5]]], dtype=float32)
        """
        return _SESSION_CALL(self, "adaptive_avg_pool1d", (x, output_size))

    def adaptive_avg_pool2d(self, x, output_size):
        """The mean of ``output_size`` windows spread over the height and
        width of an ``(N, C, H, W)`` tensor, as
        ``torch.nn.functional.adaptive_avg_pool2d``.

        ``output_size`` is an integer for both axes or an ``(height, width)``
        pair; None in the pair keeps the input's size on that axis. Each
        axis's windows follow the rule of :meth:`adaptive_avg_pool1d`.
        ``adaptive_avg_pool2d(x, 1)`` is the global average pool.

        Example::

            y = s.adaptive_avg_pool2d(x, (7, 7))
        """
        return _SESSION_CALL(self, "adaptive_avg_pool2d", (x, output_size))

    def adaptive_avg_pool3d(self, x, output_size):
        """The mean of ``output_size`` windows over the depth, height and
        width of an ``(N, C, D, H, W)`` tensor, as
        ``torch.nn.functional.adaptive_avg_pool3d``.

        ``output_size`` is an integer for all three axes or a ``(depth,
        height, width)`` triple; None keeps the input's size on that axis.
        Output ``(i, j, k)`` is the mean of depths ``floor(i * D / OD)`` up to
        ``ceil((i + 1) * D / OD)`` and the heights and widths likewise
        (PyTorch's windows).

        Example::

            y = s.adaptive_avg_pool3d(x, 1)
        """
        return _SESSION_CALL(self, "adaptive_avg_pool3d", (x, output_size))

    def adaptive_max_pool1d(self, x, output_size, return_indices=False):
        """The largest value of ``output_size`` windows spread over the length
        of an ``(N, C, L)`` tensor, as
        ``torch.nn.functional.adaptive_max_pool1d``.

        The windows are those of :meth:`adaptive_avg_pool1d`. A NaN in a
        window wins, and of tied values the first receives the gradient.
        ``return_indices`` must be False.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.arange(6, dtype=np.float32).reshape(1, 1, 6))
        ...     s.numpy(s.adaptive_max_pool1d(x, 2))
        array([[[2., 5.]]], dtype=float32)
        """
        return _SESSION_CALL(self, "adaptive_max_pool1d", (x, output_size, return_indices))

    def adaptive_max_pool2d(self, x, output_size, return_indices=False):
        """The largest value of ``output_size`` windows spread over the height
        and width of an ``(N, C, H, W)`` tensor, as
        ``torch.nn.functional.adaptive_max_pool2d``.

        ``output_size`` is an integer for both axes or a ``(height, width)``
        pair; None keeps the input's size on that axis. A NaN in a window
        wins, and of tied values the first in row-major order receives the
        gradient. ``adaptive_max_pool2d(x, 1)`` is the global max pool,
        shape ``(N, C, 1, 1)``. ``return_indices`` must be False.

        Example::

            y = s.adaptive_max_pool2d(x, 1)
        """
        return _SESSION_CALL(self, "adaptive_max_pool2d", (x, output_size, return_indices))
    # session-ops-pool end
    # session-ops-extra begin ------------------------------------- masks, selection, log-sum-exp
    def sequence_mask(self, lengths, max_length):
        """A ``(batch, max_length)`` mask of the positions inside each sequence.

        ``mask[b, t]`` is 1.0 when ``t < lengths[b]`` and 0.0 otherwise. ``lengths`` is a
        floating-point tensor holding one length per sequence (any shape with ``batch``
        values, as :meth:`scan` takes them); ``max_length`` is the number of positions.
        The mask is a float32 tensor, so it is directly a loss ``weight=``, a factor for
        masked pooling, or a ``condition`` for :meth:`where`. :meth:`attention` reads a
        floating-point mask as additive scores; to mask attention with it, pass
        ``where(mask, zero, minus_inf)``. No gradient flows through it.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     lengths = s.tensor(np.array([[1.0], [3.0]], dtype=np.float32))
        ...     s.numpy(s.sequence_mask(lengths, 4))
        array([[1., 0., 0., 0.],
               [1., 1., 1., 0.]], dtype=float32)
        """
        return _SESSION_CALL(self, "sequence_mask", (lengths, max_length))

    def topk(self, x, k, axis=-1, largest=True, sorted=True):
        """The ``k`` largest values of ``x`` along ``axis`` and their positions, as
        ``torch.topk``: a pair ``(values, indices)``.

        Both have ``x``'s shape with ``axis`` of length ``k``, in rank order (the largest
        first; with ``largest=False`` the ``k`` smallest, the smallest first). Among equal
        values the lowest position comes first, so the result is the same on every
        device; ``-0.0`` and ``0.0`` are equal, and a NaN ranks above every number.
        ``indices`` is an integer tensor (as made by :meth:`ids`) that :meth:`gather`,
        :meth:`take` and :meth:`scatter_add` accept. ``values`` is
        ``gather(x, axis, indices)``, so in a recording session the gradient flows to the
        selected positions of ``x``. The result is always sorted. Read the positions
        with ``s.numpy(indices).view(np.int32)``.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.array([[1.0, 5.0, 3.0, 5.0]], dtype=np.float32))
        ...     values, indices = s.topk(x, 2)
        ...     s.numpy(values), s.numpy(indices).view(np.int32)
        (array([[5., 5.]], dtype=float32), array([[1, 3]], dtype=int32))
        """
        return _SESSION_CALL(self, "topk", (x, k, axis, largest, sorted))

    def gather(self, x, axis, index):
        """The values of ``x`` at the positions ``index`` names along ``axis``, as
        ``torch.gather``.

        For a 2-D ``x`` and ``axis=1``, ``out[i, j] = x[i, index[i, j]]``; any rank and
        any axis work the same way. ``index`` is an integer tensor made with :meth:`ids`
        (or returned by :meth:`topk`) with ``x``'s size on every axis except ``axis``,
        each value in ``[0, x.shape[axis])``; the result has ``index``'s shape. In a
        recording session the gradient of ``x`` adds the gradient of every value taken
        from each position, so a position gathered twice gets both, added in one fixed
        order on every device.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32))
        ...     index = s.ids(np.array([[2, 0], [1, 1]]))
        ...     s.numpy(s.gather(x, 1, index))
        array([[3., 1.],
               [5., 5.]], dtype=float32)
        """
        return _SESSION_CALL(self, "gather", (x, axis, index))

    def logsumexp(self, x, axis, keepdims=False):
        """``log(sum(exp(x)))`` along ``axis``, as ``torch.logsumexp``.

        The row maximum is subtracted before the exponentials (the same arithmetic as
        :meth:`log_softmax`), so large scores give a finite result. A row whose largest
        value is infinite gives that value (``-inf`` for a row of only ``-inf``, ``inf``
        when the row holds ``inf``) and passes a zero gradient; a NaN in a row gives NaN.
        The result has ``x``'s shape without ``axis`` (``keepdims=True`` keeps it with
        length 1); a 1-D ``x`` gives one value of shape ``(1,)``. The gradient of ``x`` is
        the upstream gradient times ``softmax(x)`` along ``axis``.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.array([[0.0, 0.0], [1000.0, 1000.0]], dtype=np.float32))
        ...     s.numpy(s.logsumexp(x, axis=1))
        array([   0.6931472, 1000.6931   ], dtype=float32)
        """
        return _SESSION_CALL(self, "logsumexp", (x, axis, keepdims))

    # nn-3d-infer begin
    def flip(self, x, dims):
        """``x`` reversed along ``dims``, as ``torch.flip``.

        Every value is moved, never changed, so the result is exact. The
        gradient of ``x`` is the upstream gradient reversed along the same
        axes. An axis may be given once; negative axes count from the end.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32))
        ...     s.numpy(s.flip(x, (0, 1)))
        array([[6., 5., 4.],
               [3., 2., 1.]], dtype=float32)
        """
        return _SESSION_CALL(self, "flip", (x, dims))
    # nn-3d-infer end
    # tensor-ops begin: the tensor-op library; each method is one native call
    def einsum(self, equation, *operands):
        """Einstein summation over ``operands``, as ``numpy.einsum`` and
        ``torch.einsum``.

        ``equation`` names each operand's axes with letters (``"ij,jk->ik"``);
        one ``...`` per term stands for the axes its letters leave, and
        without ``->`` the output takes every letter used once, in
        alphabetical order. A letter repeated in one term takes a diagonal,
        and axes of length 1 broadcast. The operands are contracted from left
        to right, one matrix product per pair, so the result has the same
        bits on every device. A 1-D array is held as one column; a term with
        one letter reads it as a vector. The gradient flows to every operand.

        >>> a = s.tensor(np.arange(6, dtype=np.float32).reshape(2, 3))
        >>> b = s.tensor(np.ones((3, 4), dtype=np.float32))
        >>> s.shape(s.einsum("ij,jk->ik", a, b))
        (2, 4)
        """
        return _SESSION_CALL(self, "einsum", (equation, operands))

    def stack(self, tensors, axis=0):
        """The tensors (all of one shape) joined along a new axis ``axis``,
        as ``torch.stack``. The gradient flows back to each tensor."""
        return _SESSION_CALL(self, "stack", (tensors, axis))

    def slice(self, x, axis, start=None, stop=None, step=1):
        """``x[..., start:stop:step, ...]`` along ``axis``, with Python's
        slice rules: negative positions count from the end and both ends are
        clamped to the axis. ``step`` is at least 1 (reverse an axis with
        :meth:`flip`); the slice must not be empty. The gradient flows back
        to the selected positions of ``x``."""
        return _SESSION_CALL(self, "slice", (x, axis, start, stop, step))

    def index_select(self, x, dim, index):
        """The slices of ``x`` at ``index`` along ``dim``, as
        ``torch.index_select``. ``index`` is an integer tensor made with
        :meth:`ids`, read flat; the result is ``x``'s shape with ``dim`` the
        number of ids. A repeated id receives the sum of its gradients."""
        return _SESSION_CALL(self, "index_select", (x, dim, index))

    def roll(self, x, shifts, dims=None):
        """``x`` with each axis in ``dims`` shifted ``shifts`` places toward
        its end, wrapping around, as ``torch.roll``. Without ``dims``, ``x``
        is rolled as one flat sequence and keeps its shape. Values are moved,
        never changed."""
        return _SESSION_CALL(self, "roll", (x, shifts, dims))

    def tile(self, x, reps):
        """``x`` repeated ``reps[k]`` times along each axis, as
        ``numpy.tile`` and ``torch.Tensor.repeat``. ``reps`` may list more
        axes than ``x`` has (``x`` gains leading axes); at most four axes.
        The gradient sums the copies."""
        return _SESSION_CALL(self, "tile", (x, reps))

    def repeat(self, x, sizes):
        """``torch.Tensor.repeat``: the same as :meth:`tile`."""
        return _SESSION_CALL(self, "tile", (x, sizes))

    def repeat_interleave(self, x, repeats, dim):
        """Each element along ``dim`` repeated ``repeats`` times in place, as
        ``torch.repeat_interleave`` with one count."""
        return _SESSION_CALL(self, "repeat_interleave", (x, repeats, dim))

    def tril(self, x, diagonal=0):
        """The lower triangle of the last two axes, as ``torch.tril``: the
        values with ``column - row <= diagonal`` kept, the others 0.0."""
        return _SESSION_CALL(self, "tril", (x, diagonal))

    def triu(self, x, diagonal=0):
        """The upper triangle of the last two axes, as ``torch.triu``: the
        values with ``column - row >= diagonal`` kept, the others 0.0."""
        return _SESSION_CALL(self, "triu", (x, diagonal))

    def masked_fill(self, x, mask, value):
        """``value`` where ``mask`` is nonzero, else ``x``, as
        ``torch.Tensor.masked_fill``; ``mask`` (a float tensor, such as a
        comparison's result) broadcasts against ``x``. The gradient reaches
        ``x`` where the mask is zero."""
        return _SESSION_CALL(self, "masked_fill", (x, mask, value))

    def clamp(self, x, min=None, max=None):
        """``x`` limited by the tensors ``min`` and ``max`` (either may be
        None), as ``torch.clamp`` with tensor bounds; the bounds broadcast as
        in :meth:`add`. For number bounds use :meth:`clip`. A NaN in ``x``
        or a bound gives NaN."""
        return _SESSION_CALL(self, "clamp", (x, min, max))

    def logical_xor(self, a, b):
        """1.0 where exactly one of ``a`` and ``b`` is nonzero, else 0.0."""
        return _SESSION_CALL(self, "logical_xor", (a, b))

    def one_hot(self, codes, num_classes):
        """A one-hot encoding of ``codes``, as
        ``torch.nn.functional.one_hot`` but in float values: shape
        ``codes.shape + (num_classes,)``. ``codes`` is a tensor made with
        :meth:`ids` (a code outside ``[0, num_classes)`` raises an error) or
        a float tensor of class codes (a value that is not a class gives a
        row of zeros). No gradient flows through it."""
        return _SESSION_CALL(self, "one_hot", (codes, num_classes))

    def min(self, x, axis=None, keepdims=None):
        """The smallest value over ``axis``, with the axes and shapes of
        :meth:`max`. A NaN gives NaN; ``-0.0`` is below ``0.0``."""
        return _SESSION_CALL(self, "min", (x, axis, keepdims))

    def argmin(self, x, axis=-1, keepdims=False, int32=False):
        """The position of the smallest value along ``axis``, with the
        options of :meth:`argmax`. Among equal values the first position
        wins; a NaN is chosen first."""
        return _SESSION_CALL(self, "argmin", (x, axis, keepdims, int32))

    def var(self, x, axis=None, correction=1, keepdims=None):
        """The variance over ``axis``, as ``torch.var``:
        ``sum((x - mean) ** 2) / (N - correction)``, with the axes and
        shapes of :meth:`sum`. The gradient flows back to ``x``."""
        return _SESSION_CALL(self, "var", (x, axis, correction, keepdims))

    def std(self, x, axis=None, correction=1, keepdims=None):
        """The standard deviation over ``axis``: the square root of
        :meth:`var`."""
        return _SESSION_CALL(self, "std", (x, axis, correction, keepdims))

    def sort(self, x, axis=-1, descending=False):
        """``(values, indices)``: ``x`` sorted along ``axis``, as
        ``torch.sort(stable=True)``. Equal values keep their order. The
        indices are an integer tensor (read them with
        ``s.numpy(h).view(np.int32)``, or pass them to :meth:`gather`); the
        gradient reaches ``x`` through the values."""
        return _SESSION_CALL(self, "sort", (x, axis, descending))

    def argsort(self, x, axis=-1, descending=False):
        """The positions that sort ``x`` along ``axis`` (the indices of
        :meth:`sort`), as an integer tensor."""
        return _SESSION_CALL(self, "argsort", (x, axis, descending))

    def cumprod(self, x, axis, reverse=False):
        """The running product of ``x`` along ``axis``, as ``torch.cumprod``;
        ``reverse=True`` runs from the last position to the first. The
        products are taken in one fixed tree order (pairs, then pairs of
        pairs), the same on every device. The gradient is exact when ``x``
        holds zeros."""
        return _SESSION_CALL(self, "cumprod", (x, axis, reverse))

    def cummax(self, x, axis, reverse=False):
        """The running largest value along ``axis`` (the values of
        ``torch.cummax``)."""
        return _SESSION_CALL(self, "cummax", (x, axis, reverse))

    def cummin(self, x, axis, reverse=False):
        """The running smallest value along ``axis`` (the values of
        ``torch.cummin``)."""
        return _SESSION_CALL(self, "cummin", (x, axis, reverse))

    def scatter(self, x, dim, index, src, reduce=None):
        """A copy of ``x`` with ``src``'s values written at ``index`` along
        ``dim``, as ``torch.Tensor.scatter``. ``index`` is a tensor made with
        :meth:`ids`, of ``x``'s rank; only the corner of ``src`` of
        ``index``'s shape is read. Where several elements name one position,
        the last in row-major order of ``index`` is kept, on every device.
        ``reduce='add'`` or ``'multiply'`` combines them with ``x``'s value
        instead. The gradient flows to ``x`` and ``src`` (not with
        ``'multiply'``)."""
        return _SESSION_CALL(self, "scatter", (x, dim, index, src, reduce))

    def scatter_reduce(self, x, dim, index, src, reduce, include_self=True):
        """``torch.Tensor.scatter_reduce`` with ``include_self=True``:
        ``reduce`` is ``'sum'``, ``'prod'``, ``'mean'``, ``'amax'`` or
        ``'amin'``, folded from ``x``'s value in row-major order of
        ``index``. The gradient flows with ``'sum'`` and ``'mean'``."""
        return _SESSION_CALL(self, "scatter_reduce", (x, dim, index, src, reduce, include_self))

    def neg(self, x):
        """``-x``."""
        return _SESSION_CALL(self, "neg", (x,))

    def square(self, x):
        """``x * x``."""
        return _SESSION_CALL(self, "square", (x,))

    def rsqrt(self, x):
        """``1 / sqrt(x)``."""
        return _SESSION_CALL(self, "rsqrt", (x,))

    def outer(self, a, b):
        """The outer product, as ``torch.outer``: ``(n, m)`` with
        ``a[i] * b[j]``, ``a`` and ``b`` read flat."""
        return _SESSION_CALL(self, "outer", (a, b))

    def arange(self, start, stop=None, step=1.0):
        """``start, start + step, ...`` below ``stop`` as an ``(n, 1)``
        column (the shape :meth:`tensor` gives a 1-D array), as
        ``numpy.arange``; ``arange(n)`` counts from 0."""
        return _SESSION_CALL(self, "arange", (start, stop, step))

    def eye(self, n, m=None):
        """An ``(n, m)`` tensor with 1.0 on the main diagonal, as
        ``torch.eye``."""
        return _SESSION_CALL(self, "eye", (n, m))
    # tensor-ops end
    # onnx-ops-4 begin
    def scatter_nd(self, data, indices, updates, reduction="none"):
        """A copy of ``data`` with the slices ``indices`` names written from
        ``updates``, as ONNX ``ScatterND``.

        ``indices`` has the shape ``(..., k)`` with ``k`` at most ``data``'s
        rank; each of its rows holds integer positions (stored as float
        values, a negative one counting from the end of its axis) along
        ``data``'s first ``k`` axes and names one slice of shape
        ``data.shape[k:]``. ``updates`` has the shape
        ``indices.shape[:-1] + data.shape[k:]``. ``reduction`` is ``'none'``
        (the slice is replaced), ``'add'``, ``'mul'``, ``'min'`` or ``'max'``
        (the slice is combined with the update). When several rows name the
        same slice they are applied in row order, so with ``'none'`` the last
        one wins, as in ONNX's reference; the result is the same on every
        device. A position outside its axis raises an error. With
        ``'none'`` and ``'add'`` gradients flow to ``data`` and ``updates``
        (with ``'none'``, a replaced slice of ``data`` and an update that a
        later row overwrote take a zero gradient); ``'mul'``, ``'min'`` and
        ``'max'`` have no gradient. ``indices`` takes none.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     data = s.tensor(np.arange(1, 9, dtype=np.float32))
        ...     indices = s.tensor(np.array([[4], [3], [1], [7]], dtype=np.float32))
        ...     updates = s.tensor(np.array([9, 10, 11, 12], dtype=np.float32))
        ...     s.numpy(s.scatter_nd(data, indices, updates)).ravel()
        array([ 1., 11.,  3., 10.,  9.,  6.,  7., 12.], dtype=float32)
        """
        return _SESSION_CALL(self, "scatter_nd", (data, indices, updates, reduction))

    def non_max_suppression(self, boxes, scores, max_output_boxes_per_class=0, iou_threshold=0.0,
                            score_threshold=None, center_point_box=0):
        """The boxes non-maximum suppression keeps, as ONNX
        ``NonMaxSuppression``, in a fixed-shape form: a pair
        ``(selected_indices, count)``.

        ``boxes`` is ``(num_batches, num_boxes, 4)``: ``[y1, x1, y2, x2]``
        corners (either diagonal) with ``center_point_box=0``, or
        ``[x_center, y_center, width, height]`` with ``center_point_box=1``.
        ``scores`` is ``(num_batches, num_classes, num_boxes)``. For every
        batch and class the boxes are taken in descending score (among equal
        scores the lower box index first); a box is kept unless its
        intersection over union with a box kept before it is above
        ``iou_threshold``, until ``max_output_boxes_per_class`` are kept. With
        ``score_threshold`` a box whose score is not above it is never kept.

        ONNX returns a ``(num_selected, 3)`` tensor whose length depends on
        the data. Here ``selected_indices`` always has
        ``num_batches * num_classes * min(max_output_boxes_per_class,
        num_boxes)`` rows (one when that is zero): its leading ``count`` rows
        are the ``[batch, class, box]`` rows ONNX returns, in the same order
        (batch, then class, then score), and every row after them is
        ``[-1, -1, -1]``. Both are integer tensors (as made by :meth:`ids`);
        read them with ``s.numpy(t).view(np.int32)``. The arithmetic is in
        float32, the same on every device.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     boxes = s.tensor(np.array([[[0, 0, 1, 1], [0, 0.1, 1, 1.1], [0, 10, 1, 11]]], dtype=np.float32))
        ...     scores = s.tensor(np.array([[[0.9, 0.75, 0.6]]], dtype=np.float32))
        ...     selected, count = s.non_max_suppression(boxes, scores, 3, iou_threshold=0.5)
        ...     s.numpy(selected).view(np.int32), s.numpy(count).view(np.int32)
        (array([[ 0,  0,  0],
               [ 0,  0,  2],
               [-1, -1, -1]], dtype=int32), array([2], dtype=int32))
        """
        return _SESSION_CALL(self, "non_max_suppression", (boxes, scores, max_output_boxes_per_class,
                                                           iou_threshold, score_threshold, center_point_box))
    # onnx-ops-4 end
    # session-ops-extra end
    # scvi-1 begin ------------------------------------------------ special functions and count likelihoods
    def lgamma(self, x):
        """``log(Gamma(x))`` elementwise, as ``torch.lgamma``, for ``x >= 0``.

        ``lgamma(0)`` is ``inf``; a negative value or NaN gives NaN. The gradient is
        :meth:`digamma` of ``x`` times the upstream gradient. Float32, with a few ulps of
        error for ``x >= 6`` and an absolute error of about ``1e-6`` below it.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.array([3.0, 5.0], dtype=np.float32))
        ...     np.round(s.numpy(s.lgamma(x)), 4)  # log(2), log(24)
        array([0.6931, 3.1781], dtype=float32)
        """
        return _SESSION_CALL(self, "lgamma", (x,))

    def digamma(self, x):
        """The digamma function ``psi(x)``, the derivative of :meth:`lgamma`, as ``torch.digamma``,
        for ``x >= 0``.

        ``digamma(0)`` is ``-inf``; a negative value or NaN gives NaN. The gradient is the
        trigamma function of ``x`` times the upstream gradient.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.array([1.0], dtype=np.float32))
        ...     np.round(s.numpy(s.digamma(x)), 4)  # minus the Euler-Mascheroni constant
        array([-0.5772], dtype=float32)
        """
        return _SESSION_CALL(self, "digamma", (x,))

    def randn_like(self, x, seed=0, counter=0):
        """A tensor of ``x``'s shape holding standard-normal values, as ``torch.randn_like``.

        The values are a pure function of ``(seed, counter, position)``: the same on every
        device and every run. The result takes no gradient, so a reparameterised sample is
        ``mu + sigma * eps`` with ``eps = randn_like(mu, ...)``. Use a new ``counter`` for each
        training step; a captured :class:`Program` trained with :meth:`Program.fit` advances
        it each step, as it does a dropout's.

        Parameters
        ----------
        x : tensor
            The shape to draw; its values are not read.
        seed : int
            A 64-bit seed.
        counter : int
            The stream within the seed, ``0 <= counter < 2**32``.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     mu = s.tensor(np.zeros((2, 3), dtype=np.float32))
        ...     eps = s.randn_like(mu, seed=7, counter=0)
        ...     s.shape(eps)
        (2, 3)
        """
        return _SESSION_CALL(self, "randn_like", (x, seed, counter))

    def nb_log_prob(self, x, mu, theta, eps=1e-8):
        """The negative binomial log-likelihood of counts ``x``, elementwise.

        The mean-dispersion form scVI uses (scvi-tools ``NegativeBinomial(mu, theta).log_prob``):
        ``theta * (log(theta + eps) - log(theta + mu + eps)) + x * (log(mu + eps) -
        log(theta + mu + eps)) + lgamma(x + theta) - lgamma(theta) - lgamma(x + 1)``.
        Every argument has ``x``'s shape (broadcast a per-gene ``theta`` with
        :meth:`expand` first). The gradient reaches ``mu`` and ``theta``; ``x`` takes none.

        Parameters
        ----------
        x : tensor
            Counts (non-negative).
        mu : tensor
            Means, positive.
        theta : tensor
            Inverse dispersions, positive.
        eps : float
            Guard inside the logarithms.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.array([[0.0, 3.0]], dtype=np.float32))
        ...     mu = s.tensor(np.array([[1.0, 2.0]], dtype=np.float32))
        ...     theta = s.tensor(np.array([[0.5, 0.5]], dtype=np.float32))
        ...     s.shape(s.nb_log_prob(x, mu, theta))
        (1, 2)
        """
        return _SESSION_CALL(self, "nb_log_prob", (x, mu, theta, eps))

    def zinb_log_prob(self, x, mu, theta, pi_logits, eps=1e-8):
        """The zero-inflated negative binomial log-likelihood of counts ``x``, elementwise.

        scvi-tools ``ZeroInflatedNegativeBinomial(mu, theta, zi_logits).log_prob``: a zero count
        has likelihood ``pi + (1 - pi) NB(0)``, a positive count ``(1 - pi) NB(x)``, with
        ``pi = sigmoid(pi_logits)``. Every argument has ``x``'s shape. The gradient reaches
        ``mu``, ``theta`` and ``pi_logits``; ``x`` takes none.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.array([[0.0, 3.0]], dtype=np.float32))
        ...     mu = s.tensor(np.array([[1.0, 2.0]], dtype=np.float32))
        ...     theta = s.tensor(np.array([[0.5, 0.5]], dtype=np.float32))
        ...     logits = s.tensor(np.array([[-1.0, -1.0]], dtype=np.float32))
        ...     s.shape(s.zinb_log_prob(x, mu, theta, logits))
        (1, 2)
        """
        return _SESSION_CALL(self, "zinb_log_prob", (x, mu, theta, pi_logits, eps))

    def poisson_log_prob(self, x, rate):
        """The Poisson log-likelihood ``x log(rate) - rate - lgamma(x + 1)`` of counts ``x``,
        elementwise, as ``torch.distributions.Poisson(rate).log_prob(x)`` (``0 log 0 = 0``).

        ``rate`` has ``x``'s shape; the gradient reaches ``rate``.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.array([0.0, 2.0], dtype=np.float32))
        ...     rate = s.tensor(np.array([1.0, 2.0], dtype=np.float32))
        ...     s.shape(s.poisson_log_prob(x, rate))
        (2,)
        """
        return _SESSION_CALL(self, "poisson_log_prob", (x, rate))
    # scvi-1 end
    # scvi-2 begin ----------------------------------------------------------------------------- count samplers
    def gamma_sample(self, concentration, rate, seed=0, counter=0):
        """Gamma draws, as ``torch.distributions.Gamma(concentration, rate).sample()``.

        ``concentration`` and ``rate`` are positive tensors of one shape; the result has that shape and
        takes no gradient. Each value depends only on ``seed``, ``counter``, its position and its
        operands, so the same call gives the same values on every device. Use a new ``counter`` for each
        independent draw.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     a = s.tensor(np.full((2, 3), 2.0, dtype=np.float32))
        ...     b = s.tensor(np.ones((2, 3), dtype=np.float32))
        ...     s.shape(s.gamma_sample(a, b, seed=3, counter=0))
        (2, 3)
        """
        return _SESSION_CALL(self, "gamma_sample", (concentration, rate, seed, counter))

    def poisson_sample(self, rate, seed=0, counter=0):
        """Poisson counts (as float32 integers), as ``torch.distributions.Poisson(rate).sample()``.

        ``rate`` is a nonnegative tensor; the result has its shape and takes no gradient. Each value
        depends only on ``seed``, ``counter``, its position and its rate.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     rate = s.tensor(np.array([0.5, 4.0, 40.0], dtype=np.float32))
        ...     s.shape(s.poisson_sample(rate, seed=1, counter=0))
        (3,)
        """
        return _SESSION_CALL(self, "poisson_sample", (rate, seed, counter))
    # scvi-2 end
    # fft-2 begin --------------------------------------------------------------------- spectral transforms, AFNO2D
    def fft(self, input, n=None, dim=-1, norm=None):
        """One-dimensional discrete Fourier transform, as ``torch.fft.fft``, with gradients.

        Complex values are tensors whose last axis of 2 holds the real and imaginary parts; ``dim`` counts the
        other axes. ``n`` crops or zero-pads the axis; ``norm`` is ``"backward"`` (default), ``"ortho"`` or
        ``"forward"``. The values are those of ``mojolearn.fft.fft`` on every device.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     z = s.tensor(np.zeros((3, 8, 2), dtype=np.float32))
        ...     s.shape(s.fft(z))
        (3, 8, 2)
        """
        return _SESSION_CALL(self, "fft", (input, n, dim, norm))

    def ifft(self, input, n=None, dim=-1, norm=None):
        """Inverse of `fft`, as ``torch.fft.ifft``; takes the parameters of `fft`.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     z = s.tensor(np.zeros((3, 8, 2), dtype=np.float32))
        ...     s.shape(s.ifft(z))
        (3, 8, 2)
        """
        return _SESSION_CALL(self, "ifft", (input, n, dim, norm))

    def rfft(self, input, n=None, dim=-1, norm=None):
        """Discrete Fourier transform of a real tensor, as ``torch.fft.rfft``: the ``n // 2 + 1`` non-negative
        frequency terms along ``dim``, complex (a last axis of 2).

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.ones((2, 10), dtype=np.float32))
        ...     s.shape(s.rfft(x))
        (2, 6, 2)
        """
        return _SESSION_CALL(self, "rfft", (input, n, dim, norm))

    def irfft(self, input, n=None, dim=-1, norm=None):
        """Inverse of `rfft`, as ``torch.fft.irfft``: a real tensor with ``n`` points along ``dim`` (by default
        ``2 * (m - 1)`` for ``m`` input terms).

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     h = s.tensor(np.zeros((2, 6, 2), dtype=np.float32))
        ...     s.shape(s.irfft(h))
        (2, 10)
        """
        return _SESSION_CALL(self, "irfft", (input, n, dim, norm))

    def fftn(self, input, s=None, dim=None, norm=None):
        """N-dimensional discrete Fourier transform, as ``torch.fft.fftn``, over at most three axes.

        ``s`` gives the lengths along ``dim`` (``-1`` keeps one); with neither, every axis is transformed.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     z = s.tensor(np.zeros((4, 6, 2), dtype=np.float32))
        ...     s.shape(s.fftn(z))
        (4, 6, 2)
        """
        return _SESSION_CALL(self, "fftn", (input, s, dim, norm))

    def ifftn(self, input, s=None, dim=None, norm=None):
        """Inverse of `fftn`, as ``torch.fft.ifftn``; takes the parameters of `fftn`.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     z = s.tensor(np.zeros((4, 6, 2), dtype=np.float32))
        ...     s.shape(s.ifftn(z))
        (4, 6, 2)
        """
        return _SESSION_CALL(self, "ifftn", (input, s, dim, norm))

    def rfftn(self, input, s=None, dim=None, norm=None):
        """N-dimensional transform of a real tensor, as ``torch.fft.rfftn``: the last of ``dim`` keeps
        ``s[-1] // 2 + 1`` terms.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.ones((4, 6), dtype=np.float32))
        ...     s.shape(s.rfftn(x))
        (4, 4, 2)
        """
        return _SESSION_CALL(self, "rfftn", (input, s, dim, norm))

    def irfftn(self, input, s=None, dim=None, norm=None):
        """Inverse of `rfftn`, as ``torch.fft.irfftn``.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     h = s.tensor(np.zeros((4, 4, 2), dtype=np.float32))
        ...     s.shape(s.irfftn(h, s=(4, 6)))
        (4, 6)
        """
        return _SESSION_CALL(self, "irfftn", (input, s, dim, norm))

    def fft2(self, input, s=None, dim=(-2, -1), norm=None):
        """Two-dimensional transform, as ``torch.fft.fft2``: `fftn` over the last two axes by default.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     z = s.tensor(np.zeros((2, 4, 6, 2), dtype=np.float32))
        ...     s.shape(s.fft2(z))
        (2, 4, 6, 2)
        """
        return _SESSION_CALL(self, "fftn", (input, s, dim, norm))

    def ifft2(self, input, s=None, dim=(-2, -1), norm=None):
        """Inverse of `fft2`, as ``torch.fft.ifft2``.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     z = s.tensor(np.zeros((2, 4, 6, 2), dtype=np.float32))
        ...     s.shape(s.ifft2(z))
        (2, 4, 6, 2)
        """
        return _SESSION_CALL(self, "ifftn", (input, s, dim, norm))

    def rfft2(self, input, s=None, dim=(-2, -1), norm=None):
        """Two-dimensional transform of a real tensor, as ``torch.fft.rfft2``.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.ones((2, 4, 6), dtype=np.float32))
        ...     s.shape(s.rfft2(x))
        (2, 4, 4, 2)
        """
        return _SESSION_CALL(self, "rfftn", (input, s, dim, norm))

    def irfft2(self, input, s=None, dim=(-2, -1), norm=None):
        """Inverse of `rfft2`, as ``torch.fft.irfft2``.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     h = s.tensor(np.zeros((2, 4, 4, 2), dtype=np.float32))
        ...     s.shape(s.irfft2(h, s=(4, 6)))
        (2, 4, 6)
        """
        return _SESSION_CALL(self, "irfftn", (input, s, dim, norm))

    def afno2d(self, x, w1, b1, w2, b2, num_blocks=8, sparsity_threshold=0.01, hard_thresholding_fraction=1.0):
        """FourCastNet's adaptive Fourier neural operator block (``AFNO2D.forward``), with gradients.

        ``x`` is ``(B, H, W, C)`` with ``C`` (the hidden size) divisible by ``num_blocks``. Its ``rfft2`` modes
        (norm "ortho") pass through a block-diagonal complex two-layer MLP, ``relu(modes @ w1 + b1) @ w2 + b2``,
        at the kept modes (``hard_thresholding_fraction`` of ``H // 2 + 1``), then a soft shrink by
        ``sparsity_threshold``; the result is transformed back by ``irfft2`` and added to ``x``.

        Parameters
        ----------
        x : tensor (B, H, W, C)
        w1 : tensor (2, num_blocks, block_size, block_size * hidden_size_factor)
        b1 : tensor (2, num_blocks, block_size * hidden_size_factor)
        w2 : tensor (2, num_blocks, block_size * hidden_size_factor, block_size)
        b2 : tensor (2, num_blocks, block_size)
            FourCastNet's parameters: plane 0 holds the real parts, plane 1 the imaginary parts.
        num_blocks : int, default 8
        sparsity_threshold : float, default 0.01
        hard_thresholding_fraction : float, default 1.0

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> rng = np.random.default_rng(0)
        >>> with ops.Session() as s:
        ...     x = s.tensor(rng.standard_normal((1, 4, 6, 4)).astype(np.float32))
        ...     w1 = s.tensor(0.02 * rng.standard_normal((2, 2, 2, 2)).astype(np.float32))
        ...     b1 = s.tensor(0.02 * rng.standard_normal((2, 2, 2)).astype(np.float32))
        ...     w2 = s.tensor(0.02 * rng.standard_normal((2, 2, 2, 2)).astype(np.float32))
        ...     b2 = s.tensor(0.02 * rng.standard_normal((2, 2, 2)).astype(np.float32))
        ...     s.shape(s.afno2d(x, w1, b1, w2, b2, num_blocks=2))
        (1, 4, 6, 4)
        """
        return _SESSION_CALL(self, "afno2d", (x, w1, b1, w2, b2, num_blocks, sparsity_threshold,
                                             hard_thresholding_fraction))
    # fft-2 end
    # session-ops-rest begin ---------------------------------------- norms, attention, losses, state-space scans
    def batch_norm(self, input, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1,
                   eps=1e-5):
        """Batch normalization over the channel axis, as ``torch.nn.functional.batch_norm``.

        ``input`` is ``(N, C)`` or ``(N, C, ...)``: each channel is normalized over the batch and every axis
        after it, then scaled by ``weight`` and shifted by ``bias`` (``C`` values each, both given or both
        None). With ``training=True`` the batch's mean and (biased) variance normalize, and ``running_mean``
        and ``running_var`` are updated in place as
        ``running = (1 - momentum) * running + momentum * statistic`` (the variance unbiased); they must
        then be state tensors made with :meth:`state`, or both None. With ``training=False`` the running
        statistics normalize. The result has ``input``'s shape; the gradient flows to ``input``, ``weight``
        and ``bias``.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session(record=True) as s:
        ...     x = s.tensor(np.random.default_rng(0).standard_normal((8, 3, 4, 4), dtype=np.float32))
        ...     mean, var = s.state(np.zeros(3, np.float32)), s.state(np.ones(3, np.float32))
        ...     w = s.tensor(np.ones(3, np.float32), requires_grad=True)
        ...     b = s.tensor(np.zeros(3, np.float32), requires_grad=True)
        ...     y = s.batch_norm(x, mean, var, w, b, training=True)
        """
        return _SESSION_CALL(self, "batch_norm",
                             (input, running_mean, running_var, weight, bias, training, momentum, eps))

    def group_norm(self, input, num_groups, weight=None, bias=None, eps=1e-5):
        """Group normalization, as ``torch.nn.functional.group_norm``.

        ``input`` is ``(N, C, ...)``; its ``C`` channels are split into ``num_groups`` groups (which must
        divide ``C``), and every group of every sample is normalized with its own mean and (biased)
        variance, then scaled by ``weight`` and shifted by ``bias`` (``C`` values each, both given or both
        None). The result has ``input``'s shape.

        Example
        -------
        >>> y = s.group_norm(x, num_groups=2, weight=w, bias=b)  # doctest: +SKIP
        """
        return _SESSION_CALL(self, "group_norm", (input, num_groups, weight, bias, eps))

    def instance_norm(self, input, running_mean=None, running_var=None, weight=None, bias=None,
                      use_input_stats=True, momentum=0.1, eps=1e-5):
        """Instance normalization, as ``torch.nn.functional.instance_norm``.

        Every channel of every sample of ``input`` ``(N, C, ...)`` is normalized over the axes after the
        channel axis (at least two values), then scaled by ``weight`` and shifted by ``bias`` (``C`` values
        each, both given or both None). With running statistics and ``use_input_stats=True`` the
        statistics are updated in place with ``momentum`` (state tensors made with :meth:`state`); with
        ``use_input_stats=False`` the running statistics normalize.

        Example
        -------
        >>> y = s.instance_norm(x, weight=w, bias=b)  # doctest: +SKIP
        """
        return _SESSION_CALL(self, "instance_norm", (input, running_mean, running_var, weight, bias,
                                                     use_input_stats, momentum, eps))

    def prelu(self, input, weight):
        """``max(0, x) + weight * min(0, x)``, as ``torch.nn.functional.prelu``.

        ``weight`` holds one slope shared by every element, or one slope per channel (axis 1 of
        ``input``). The gradient flows to ``input`` and ``weight``.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> with ops.Session() as s:
        ...     x = s.tensor(np.array([[-2.0, 3.0]], dtype=np.float32))
        ...     s.numpy(s.prelu(x, s.tensor(np.array([0.25], dtype=np.float32))))
        array([[-0.5,  3. ]], dtype=float32)
        """
        return _SESSION_CALL(self, "prelu", (input, weight))

    def mish(self, input):
        """``x * tanh(softplus(x))`` elementwise, as ``torch.nn.functional.mish``.

        Example
        -------
        >>> y = s.mish(x)  # doctest: +SKIP
        """
        return _SESSION_CALL(self, "mish", (input,))

    def multi_head_attention(self, query, key, value, num_heads, in_proj_weight, in_proj_bias, out_proj_weight,
                             out_proj_bias, key_lengths=None, attn_mask=None, is_causal=False, dropout_p=0.0,
                             training=True, seed=0, counter=0):
        """Multi-head attention with input and output projections, as ``torch.nn.MultiheadAttention``
        with ``batch_first=True``.

        ``query`` is ``(batch, L, embed_dim)``. ``key`` and ``value`` are the same tensor: ``query`` itself
        for self-attention, or another ``(batch, S, kdim)`` sequence for cross-attention. The weights use the
        ``(in, out)`` layout of :meth:`linear`, the transpose of PyTorch's:

        - self-attention: ``in_proj_weight`` ``(embed_dim, 3 * embed_dim)`` with the query, key and value
          columns in that order (PyTorch's ``in_proj_weight.T``), ``in_proj_bias`` ``3 * embed_dim`` values;
        - cross-attention: ``in_proj_weight`` a pair ``(query weight (embed_dim, embed_dim), key and value
          weight (kdim, 2 * embed_dim))`` and ``in_proj_bias`` a pair of ``embed_dim`` and ``2 * embed_dim``
          values;
        - ``out_proj_weight`` ``(embed_dim, embed_dim)``, ``out_proj_bias`` ``embed_dim`` values.

        Both biases are given or both None. ``num_heads`` must divide ``embed_dim``; each head attends with
        ``softmax(q k^T / sqrt(head_dim))``. ``is_causal=True`` lets query ``i`` see keys ``0..i``.
        ``key_lengths`` (one float per batch row) masks the keys at positions at or after the row's length,
        as a ``key_padding_mask`` that is True on the padded tail. An arbitrary ``attn_mask`` is refused:
        use :meth:`attention`. With ``training=True`` and ``dropout_p > 0`` the attention weights take
        dropout with the mask of ``seed`` and ``counter`` (use a new ``counter`` every step). The result is
        ``(batch, L, embed_dim)``; the attention weights are not returned.

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> rng = np.random.default_rng(0)
        >>> with ops.Session(record=True) as s:
        ...     x = s.tensor(rng.standard_normal((2, 5, 8), dtype=np.float32))
        ...     w_in = s.tensor(rng.standard_normal((8, 24), dtype=np.float32) * 0.2, requires_grad=True)
        ...     b_in = s.tensor(np.zeros(24, np.float32), requires_grad=True)
        ...     w_out = s.tensor(rng.standard_normal((8, 8), dtype=np.float32) * 0.2, requires_grad=True)
        ...     b_out = s.tensor(np.zeros(8, np.float32), requires_grad=True)
        ...     y = s.multi_head_attention(x, x, x, 2, w_in, b_in, w_out, b_out, is_causal=True)
        """
        return _SESSION_CALL(self, "multi_head_attention",
                             (query, key, value, num_heads, in_proj_weight, in_proj_bias, out_proj_weight,
                              out_proj_bias, key_lengths, attn_mask, is_causal, dropout_p, training, seed, counter))

    def positional_encoding(self, x, dropout_p=0.0, training=True, seed=0, counter=0):
        """``x`` plus the sinusoidal positional encoding of the original Transformer.

        ``x`` is ``(..., length, d_model)`` with ``d_model`` even and ``length`` at most 8192; position
        ``p`` adds ``sin(p / 10000^(2j / d_model))`` to feature ``2j`` and the cosine to feature ``2j + 1``.
        With ``training=True`` and ``dropout_p > 0`` dropout follows (the mask of ``seed`` and ``counter``).
        PyTorch has no function of this name; this is the ``PositionalEncoding`` module of its transformer
        tutorial. The gradient of ``x`` is the incoming gradient.

        Example
        -------
        >>> y = s.positional_encoding(x)  # doctest: +SKIP
        """
        return _SESSION_CALL(self, "positional_encoding", (x, dropout_p, training, seed, counter))

    def smooth_l1_loss(self, input, target, reduction="mean", beta=1.0):
        """The smooth L1 loss, as ``torch.nn.functional.smooth_l1_loss``: ``0.5 d^2 / beta`` where
        ``|d| < beta``, else ``|d| - 0.5 beta`` (``d = input - target``), averaged (``"mean"``) or summed
        (``"sum"``). ``beta=0`` is the L1 loss.

        Example
        -------
        >>> loss = s.smooth_l1_loss(prediction, target, beta=0.5)  # doctest: +SKIP
        """
        return _SESSION_CALL(self, "smooth_l1_loss", (input, target, reduction, beta))

    def nll_loss(self, input, target, weight=None, ignore_index=-100, reduction="mean"):
        """The negative log-likelihood loss, as ``torch.nn.functional.nll_loss``.

        ``input`` is ``(N, C)`` log-probabilities (for example from :meth:`log_softmax`) and ``target``
        ``N`` class ids made with :meth:`ids`, each in ``[0, C)``. The loss is ``-input[n, target[n]]``
        averaged over the rows (``"mean"``) or summed (``"sum"``). Class weights and ``ignore_index`` are
        not supported.

        Example
        -------
        >>> loss = s.nll_loss(s.log_softmax(logits), s.ids(labels))  # doctest: +SKIP
        """
        return _SESSION_CALL(self, "nll_loss", (input, target, weight, ignore_index, reduction))

    def kl_div(self, input, target, reduction="mean", log_target=False):
        """The Kullback-Leibler divergence loss, as ``torch.nn.functional.kl_div``.

        ``input`` holds log-probabilities and ``target`` probabilities of the same shape; each term is
        ``target * (log(target) - input)``, 0 where ``target`` is 0. ``"batchmean"`` divides the sum by the
        rows (the divergence per sample), ``"mean"`` by the elements, ``"sum"`` by nothing.

        Example
        -------
        >>> loss = s.kl_div(s.log_softmax(logits), teacher_probs, reduction="batchmean")  # doctest: +SKIP
        """
        return _SESSION_CALL(self, "kl_div", (input, target, reduction, log_target))

    def binary_cross_entropy_with_logits(self, input, target, weight=None, reduction="mean", pos_weight=None):
        """Binary cross-entropy of ``sigmoid(input)`` against ``target`` in ``[0, 1]``, computed stably
        from the logits, as ``torch.nn.functional.binary_cross_entropy_with_logits``.

        ``pos_weight`` (a float, one weight for every output) multiplies the positive term:
        ``-(pos_weight * y * log(sigmoid(x)) + (1 - y) * log(1 - sigmoid(x)))``. A per-element ``weight``
        is taken by :meth:`bce_with_logits`.

        Example
        -------
        >>> loss = s.binary_cross_entropy_with_logits(logits, y, pos_weight=3.0)  # doctest: +SKIP
        """
        return _SESSION_CALL(self, "binary_cross_entropy_with_logits", (input, target, weight, reduction, pos_weight))

    def ctc_loss(self, log_probs, targets, input_lengths, target_lengths, blank=0, reduction="mean",
                 zero_infinity=False):
        """The connectionist temporal classification loss, as ``torch.nn.functional.ctc_loss``.

        ``log_probs`` is ``(T, N, C)`` log-probabilities over ``C`` classes (``blank`` one of them);
        ``targets`` is ``(N, S)``, each row's first ``target_lengths[n]`` entries its labels (never
        ``blank``); ``input_lengths`` and ``target_lengths`` hold ``N`` lengths. Targets and lengths may be
        made with :meth:`ids` or :meth:`tensor`. The loss is the negative log-likelihood of each target over
        every alignment of the row's first ``input_lengths[n]`` steps; ``"mean"`` divides each row's loss by
        its target length and averages over the batch, ``"sum"`` adds them. ``zero_infinity=True`` gives 0
        (and gradient 0) for a row no alignment can produce. Only ``log_probs`` takes a gradient.

        Example
        -------
        >>> loss = s.ctc_loss(s.log_softmax(logits), targets, in_lens, tgt_lens)  # doctest: +SKIP
        """
        return _SESSION_CALL(self, "ctc_loss",
                             (log_probs, targets, input_lengths, target_lengths, blank, reduction, zero_infinity))

    def selective_scan(self, u, delta, A_log, B, C, D):
        """The Mamba selective scan over ``(batch, length)`` sequences, the core of :meth:`mamba_block`.

        ``u`` and ``delta`` are ``(..., length, dim)``, ``B`` and ``C`` ``(..., length, state)`` (state 4,
        8 or 16), ``A_log`` ``(dim, state)`` and ``D`` ``dim`` values. With ``A = -exp(A_log)``, the state
        ``h[t] = exp(delta[t] A) h[t-1] + delta[t] B[t] u[t]`` from ``h[-1] = 0`` gives the output
        ``y[t] = C[t] . h[t] + D u[t]``, ``(..., length, dim)``. Every input takes a gradient.

        Example
        -------
        >>> y = s.selective_scan(u, delta, A_log, B, C, D)  # doctest: +SKIP
        """
        return _SESSION_CALL(self, "selective_scan", (u, delta, A_log, B, C, D))

    def ssd_scan(self, x, dt, A_log, D):
        """The Mamba-2 state-space dual scan over ``(batch, length)`` sequences.

        ``x`` is ``(..., length, heads * 64 + 256)``, each row ``[values | B | C]`` (64 values per head,
        then 128 ``B`` and 128 ``C`` states shared by the heads); ``dt`` ``(..., length, heads)``, already
        positive (for example after :meth:`softplus`); ``A_log`` and ``D`` ``heads`` values each. The result
        is ``(..., length, heads * 64)``.

        Example
        -------
        >>> y = s.ssd_scan(xbc, s.softplus(dt), A_log, D)  # doctest: +SKIP
        """
        return _SESSION_CALL(self, "ssd_scan", (x, dt, A_log, D))

    def trapezoid_scan(self, v, k, q, dt, A, trap, D, heads):
        """The Mamba-3 trapezoid scan over ``(batch, length)`` sequences.

        ``v`` is ``(..., length, heads * P)``, ``k`` and ``q`` ``(..., length, heads * N)``, ``dt``, ``A``
        and ``trap`` ``(..., length, heads)``, ``D`` ``heads`` values. The result is
        ``(..., length, heads * P)``.

        Example
        -------
        >>> y = s.trapezoid_scan(v, k, q, dt, A, trap, D, heads=2)  # doctest: +SKIP
        """
        return _SESSION_CALL(self, "trapezoid_scan", (v, k, q, dt, A, trap, D, heads))
    # session-ops-rest end
    # gnn-edge-1 begin ---------------------------------------- message passing with edge features
    def nn_conv(self, x, src, dst, weight, aggr="add", root_weight=None, bias=None):
        """The edge-conditioned convolution, as ``torch_geometric.nn.NNConv`` (``ECConv``).

        This is not PyG's ``EdgeConv`` (which applies a network to ``[x_i, x_j - x_i]``). PyG's
        ``root_weight=True, bias=True`` defaults correspond to passing both tensors; here each term is added
        only when its tensor is given.

        Each edge ``e`` from node ``src[e]`` to node ``dst[e]`` carries its own ``(in, out)`` matrix
        ``W_e``, and node ``i`` receives

            ``y_i = aggr_{e : dst[e] = i} x_{src[e]} W_e  (+ x_i root_weight)  (+ bias)``.

        ``W_e`` is usually the output of a network applied to the edge features, built from Session
        operations (for example :meth:`linear` and :meth:`relu`), so the whole layer trains end to end.
        The messages of a node are aggregated in ascending edge order, so the result is the same bits on
        every device.

        Parameters
        ----------
        x : tensor or (tensor, tensor)
            Node features ``(num_nodes, in_channels)``, or PyG's bipartite pair ``(x_src, x_dst)``: the
            messages gather ``x_src``, the result has one row per ``x_dst`` row and the root term reads
            ``x_dst``.
        src, dst : ids tensor
            The source and target node of each edge (made with :meth:`ids`), ``num_edges`` each; PyG's
            ``edge_index[0]`` and ``edge_index[1]``.
        weight : tensor
            ``(num_edges, in_channels, out_channels)`` or ``(num_edges, in_channels * out_channels)``.
        aggr : {'add', 'sum', 'mean', 'max'}, default 'add'
            How the messages of a node are combined. A node no edge reaches gets 0. PyG's other
            aggregations ('min', 'mul', lists of aggregations) are refused.
        root_weight : tensor, optional
            ``(in_channels, out_channels)`` (``x_dst``'s width for a pair): adds ``x_i root_weight``
            (PyG's ``root_weight=True``).
        bias : tensor, optional
            ``(1, out_channels)``.

        Returns
        -------
        tensor
            ``(num_nodes, out_channels)`` (``x_dst``'s rows for a pair).

        Example
        -------
        >>> import numpy as np
        >>> from mojolearn import ops
        >>> rng = np.random.default_rng(0)
        >>> with ops.Session() as s:
        ...     x = s.tensor(rng.standard_normal((4, 3), dtype=np.float32))
        ...     src = s.ids(np.array([0, 1, 2, 3, 0]))
        ...     dst = s.ids(np.array([1, 2, 3, 0, 2]))
        ...     edge_attr = s.tensor(rng.standard_normal((5, 2), dtype=np.float32))
        ...     theta = s.tensor(rng.standard_normal((2, 3 * 8), dtype=np.float32))
        ...     w = s.linear(edge_attr, theta)
        ...     s.shape(s.nn_conv(x, src, dst, w, aggr="mean"))
        (4, 8)
        """
        return _SESSION_CALL(self, "nn_conv", (x, src, dst, weight, aggr, root_weight, bias))

    def dmpnn(self, atom_features, bond_features, src, dst, rev, batch, num_molecules, W_i, W_h, W_o, b_o,
              b_i=None, b_h=None, depth=3, activation="relu", aggregation="mean", aggregation_norm=100.0,
              atom_messages=False, undirected=False, dropout=0.0, training=False, seed=0, counter=0, ffn=(),
              ffn_activation=None, V_d=None, W_d=None, b_d=None, X_d=None, batch_norm=False, ffn_dropout=None):
        """Chemprop's directed message passing neural network (D-MPNN) over a batch of molecules.

        The molecules form one graph: every bond appears as two directed bonds ``src[b] -> dst[b]``, and
        ``rev[b]`` is the reverse of bond ``b``. With bond messages (the default) each directed bond keeps a
        hidden state: ``H0 = [V[src], E] W_i (+ b_i)``, ``H = act(H0)``, then ``depth - 1`` times
        ``M_b = sum of H over the bonds into src[b], minus H[rev[b]]`` and
        ``H = dropout(act(H0 + M W_h (+ b_h)))``. With ``atom_messages=True``, ``H0 = V[src] W_i (+ b_i)``
        and ``M_b`` is the sum of ``[H, E]`` over the bonds into ``src[b]``. Each atom then sums the states
        of its incoming bonds, ``h_v = dropout(act([V, M_v] W_o + b_o))``, and each molecule aggregates its
        atoms. An optional feed-forward head follows: a linear layer, then ``act, dropout, linear`` for each
        further layer. Every sum is taken in a fixed order, so the result is the same bits on every device.

        Parameters
        ----------
        atom_features : tensor
            ``(num_atoms, atom_fdim)``.
        bond_features : tensor
            ``(num_bonds, bond_fdim)``, one row per directed bond.
        src, dst : ids tensor
            The atom each directed bond leaves and enters, ``num_bonds`` each.
        rev : ids tensor or None
            The reverse of each directed bond. Required for bond messages and for ``undirected=True``.
        batch : ids tensor
            The molecule of each atom, ``num_atoms`` ids in ``[0, num_molecules)``.
        num_molecules : int
            The number of molecules.
        W_i : tensor
            ``(atom_fdim + bond_fdim, hidden_size)``, or ``(atom_fdim, hidden_size)`` with atom messages.
        W_h : tensor
            ``(hidden_size, hidden_size)``, or ``(hidden_size + bond_fdim, hidden_size)`` with atom messages.
        W_o, b_o : tensor
            ``(atom_fdim + hidden_size, hidden_size)`` and ``(1, hidden_size)``.
        b_i, b_h : tensor, optional
            ``(1, hidden_size)`` biases of ``W_i`` and ``W_h`` (chemprop's ``bias=True``).
        depth : int, default 3
            The number of message-passing steps (``depth - 1`` updates after the initial state).
        activation : str, default 'relu'
            'relu', 'leakyrelu', 'tanh', 'elu', 'selu', 'silu' (or 'swish'), 'gelu' or 'sigmoid'.
        aggregation : {'mean', 'sum', 'norm'}, default 'mean'
            How each molecule combines its atoms; 'norm' is the sum divided by ``aggregation_norm``.
            chemprop's command line trains with 'norm'.
        aggregation_norm : float, default 100.0
        atom_messages : bool, default False
            Pass messages on atoms instead of bonds (chemprop's ``AtomMessagePassing``).
        undirected : bool, default False
            Average each bond's state with its reverse's before every update.
        dropout : float, default 0.0
            The dropout probability, applied when ``training=True``.
        training : bool, default False
        seed, counter : int
            The dropout masks are a pure function of ``(seed, counter, position)``; use a new ``counter``
            for each training step. A :class:`Program` trained with :meth:`Program.fit` advances it each
            step.
        ffn : sequence of (weight, bias) pairs, default ()
            The head's layers: ``(in, out)`` weights and ``(1, out)`` biases, the first taking
            ``hidden_size`` inputs.
        ffn_activation : str, optional
            The head's activation; ``activation`` when None.
        V_d, W_d, b_d : tensor, optional
            Extra atom descriptors ``(num_atoms, d_vd)`` and their layer, ``(hidden_size + d_vd,
            hidden_size + d_vd)`` and ``(1, hidden_size + d_vd)``: after the output layer each atom becomes
            ``dropout([h_v, V_d] W_d + b_d)`` (chemprop's ``d_vd``).
        X_d : tensor, optional
            Extra molecule descriptors ``(num_molecules, d_xd)``, joined to each fingerprint before the head.
        batch_norm : bool, default False
            ``True`` is refused: pass ``ffn=()`` and ``X_d=None``, apply :meth:`batch_norm` to the
            fingerprints, join ``X_d`` (chemprop normalises before joining the descriptors), then the head's
            :meth:`linear` layers.
        ffn_dropout : float, optional
            The head's dropout probability (chemprop's predictor ``dropout``); ``dropout`` when None.

        Returns
        -------
        tensor
            ``(num_molecules, hidden_size)``, or with a head ``(num_molecules, outputs)``: the head's raw
            outputs (chemprop's training outputs); apply a sigmoid, a softmax or the target scaling for
            chemprop's ``predict`` outputs. chemprop's default head (``n_layers=1``) is two ``ffn`` pairs.

        Example
        -------
        Two molecules, a three-atom chain and a two-atom molecule, with a one-layer head:

        >>> import numpy as np
        >>> from mojolearn import ops
        >>> rng = np.random.default_rng(0)
        >>> def init(*shape):
        ...     return (0.1 * rng.standard_normal(shape)).astype(np.float32)
        >>> with ops.Session() as s:
        ...     V, E = s.tensor(init(5, 4)), s.tensor(init(6, 2))
        ...     src, dst = s.ids(np.array([0, 1, 1, 2, 3, 4])), s.ids(np.array([1, 0, 2, 1, 4, 3]))
        ...     rev, batch = s.ids(np.array([1, 0, 3, 2, 5, 4])), s.ids(np.array([0, 0, 0, 1, 1]))
        ...     W_i, W_h, W_o, b_o = s.tensor(init(6, 8)), s.tensor(init(8, 8)), s.tensor(init(12, 8)), s.tensor(init(1, 8))
        ...     head = [(s.tensor(init(8, 1)), s.tensor(init(1, 1)))]
        ...     y = s.dmpnn(V, E, src, dst, rev, batch, 2, W_i, W_h, W_o, b_o, depth=3, ffn=head)
        ...     s.shape(y)
        (2, 1)
        """
        return _SESSION_CALL(self, "dmpnn", (atom_features, bond_features, src, dst, rev, batch, num_molecules,
                                             W_i, W_h, W_o, b_o, b_i, b_h, depth, activation, aggregation,
                                             aggregation_norm, atom_messages, undirected, dropout, training, seed,
                                             counter, ffn, ffn_activation, V_d, W_d, b_d, X_d, batch_norm,
                                             ffn_dropout))

    def mesh_block(self, grid_nodes, mesh_nodes, grid2mesh, mesh, mesh2grid, weights, activation="swish", eps=1e-5,
                   gnn_msg_steps=None):
        """GraphCast's encoder-processor-decoder over a grid and a mesh.

        Three edge sets connect the two node sets: ``grid2mesh`` (grid to mesh), ``mesh`` (mesh to mesh)
        and ``mesh2grid`` (mesh to grid), each a ``(features, src, dst)`` triple of an edge feature tensor
        and two ids tensors. Every node set and edge set is first embedded by its own MLP. The encoder is one
        interaction network step on ``grid2mesh``: each edge is updated from ``[edge, sender, receiver]``,
        each mesh node from ``[node, sum of its incoming updated edges]``, with residual connections, and the
        grid nodes by their own MLP. The processor repeats such a step on the ``mesh`` edges, each step with
        its own weights; the decoder is one step on ``mesh2grid`` updating the grid nodes, and an output MLP
        gives the grid predictions. Every MLP is ``Linear, activation, Linear, LayerNorm`` (one hidden
        layer, GraphCast's ``mlp_num_hidden_layers=1``; the output MLP has no LayerNorm). The latent and
        hidden sizes follow from the weights' shapes. The sums are taken in a fixed order, so the result is
        the same bits on every device.

        Parameters
        ----------
        grid_nodes, mesh_nodes : tensor
            ``(num_grid, grid_features)`` and ``(num_mesh, mesh_features)``.
        grid2mesh, mesh, mesh2grid : tuple
            ``(features, src, dst)``: ``(num_edges, edge_features)`` and two ids tensors of the sending and
            receiving node of each edge.
        weights : sequence of tensors
            Six per MLP, ``W1 (in, hidden), b1 (1, hidden), W2 (hidden, out), b2 (1, out),
            ln_weight (1, out), ln_bias (1, out)``, in this order: the embedders of the grid nodes, the mesh
            nodes, the grid2mesh, mesh and mesh2grid edges; the encoder's edge, mesh-node and grid-node MLPs;
            the edge and node MLPs of each processor step; the decoder's edge and grid-node MLPs; then the
            output MLP's four, ``W1, b1, W2, b2``. That is ``64 + 12 * processor_steps`` tensors, and the
            number of processor steps follows from it.
        activation : str, default 'swish'
            'swish' (or 'silu'), 'relu', 'leakyrelu', 'tanh', 'elu', 'selu', 'gelu' or 'sigmoid'.
        eps : float, default 1e-5
            The LayerNorm epsilon.
        gnn_msg_steps : int, optional
            GraphCast's number of processor steps; when given it must match the weights.

        Returns
        -------
        tensor
            ``(num_grid, outputs)``.

        Example
        -------
        Six grid points, two mesh nodes, one processor step:

        >>> import numpy as np
        >>> from mojolearn import ops
        >>> rng = np.random.default_rng(0)
        >>> H = 8
        >>> with ops.Session() as s:
        ...     def mlp(i, o, norm=True):
        ...         w = [s.tensor((0.1 * rng.standard_normal((i, H))).astype(np.float32)),
        ...              s.tensor(np.zeros((1, H), np.float32)),
        ...              s.tensor((0.1 * rng.standard_normal((H, o))).astype(np.float32)),
        ...              s.tensor(np.zeros((1, o), np.float32))]
        ...         if norm:
        ...             w += [s.tensor(np.ones((1, o), np.float32)), s.tensor(np.zeros((1, o), np.float32))]
        ...         return w
        ...     grid = s.tensor(rng.standard_normal((6, 3)).astype(np.float32))
        ...     mesh = s.tensor(rng.standard_normal((2, 3)).astype(np.float32))
        ...     g2m = (s.tensor(rng.standard_normal((6, 2)).astype(np.float32)),
        ...            s.ids(np.array([0, 1, 2, 3, 4, 5])), s.ids(np.array([0, 0, 0, 1, 1, 1])))
        ...     m2m = (s.tensor(rng.standard_normal((2, 2)).astype(np.float32)),
        ...            s.ids(np.array([0, 1])), s.ids(np.array([1, 0])))
        ...     m2g = (s.tensor(rng.standard_normal((6, 2)).astype(np.float32)),
        ...            s.ids(np.array([0, 0, 0, 1, 1, 1])), s.ids(np.array([0, 1, 2, 3, 4, 5])))
        ...     weights = (mlp(3, H) + mlp(3, H) + mlp(2, H) + mlp(2, H) + mlp(2, H)
        ...                + mlp(3 * H, H) + mlp(2 * H, H) + mlp(H, H)
        ...                + mlp(3 * H, H) + mlp(2 * H, H)
        ...                + mlp(3 * H, H) + mlp(2 * H, H)
        ...                + mlp(H, 1, norm=False))
        ...     s.shape(s.mesh_block(grid, mesh, g2m, m2m, m2g, weights))
        (6, 1)
        """
        return _SESSION_CALL(self, "mesh_block", (grid_nodes, mesh_nodes, grid2mesh, mesh, mesh2grid, weights,
                                                  activation, eps, gnn_msg_steps))
    # gnn-edge-1 end


class Program:
    """A model captured from an inference :class:`Session`, run in one call.

    Made by :meth:`Session.capture` or :meth:`Session.load_program`.
    :meth:`run` uploads new input arrays, runs every captured operation on
    the device and returns the outputs: the same values, to the bit, as
    calling the operations one by one, with one call instead of one per
    operation.

    Attributes
    ----------
    input_shapes : tuple of tuple of int
        The shape each input array of :meth:`run` must have.
    input_kinds : tuple of int
        0 for an input of values, 1 for an input of integer ids (a tensor
        made with :meth:`Session.ids`).
    output_shapes : tuple of tuple of int
        The shapes of the arrays :meth:`run` returns.
    params : tuple of int
        Handles of the session tensors the program reads as parameters.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import ops
    >>> rng = np.random.default_rng(0)
    >>> W1 = rng.standard_normal((4, 8), dtype=np.float32)
    >>> W2 = rng.standard_normal((8, 2), dtype=np.float32)
    >>> with ops.Session() as s:
    ...     x = s.tensor(np.zeros((32, 4), np.float32))
    ...     h = s.linear(x, s.tensor(W1), activation="relu")
    ...     y = s.softmax(s.linear(h, s.tensor(W2)))
    ...     model = s.capture(inputs=[x], outputs=[y])
    ...     s.reset()
    ...     proba = model.run(rng.standard_normal((32, 4), dtype=np.float32))
    """

    def __init__(self, session, info):
        return _SESSION_CALL(session, "program_init", (self, info))

    def run(self, *arrays, dynamic_shapes=False, optimize=False):
        """Run the program on new input arrays (see :meth:`Session.run`)."""
        return _PROGRAM_CALL(self, "run", (arrays, dynamic_shapes, optimize, False))

    def inspect(self, *, optimize=False):
        """Return the graph's operations, references, attributes and shapes."""
        return _PROGRAM_CALL(self, "inspect", (optimize,))

    def profile(self, *arrays, dynamic_shapes=False, optimize=False):
        """Run and return outputs with per-node timing and storage accounting."""
        return _PROGRAM_CALL(self, "profile", (arrays, dynamic_shapes, optimize, True))

    def run_if(self, condition, otherwise, *arrays, optimize=False):
        """Evaluate a scalar condition graph and execute its selected branch."""
        return _PROGRAM_CALL(self, "run_if", (condition, otherwise, arrays, 0, optimize, None, None))

    def run_dynamic(self, *arrays, optimize=False, profile=False):
        """Replay on compatible input ranks and dimensions, deriving every output shape."""
        return _PROGRAM_CALL(self, "run_dynamic", (arrays, 2, optimize, profile))

    def vjp_if(self, condition, otherwise, *arrays, seeds, parameters=None):
        """Differentiate the selected branch against output seeds in one native call."""
        return _PROGRAM_CALL(self, "vjp_if", (condition, otherwise, arrays, 0, False, seeds, parameters))

    def vjp_while(self, *arrays, condition, max_iterations, seeds, parameters=None):
        """Differentiate the executed loop iterations against final output seeds."""
        return _PROGRAM_CALL(self, "vjp_while", (condition, None, arrays, max_iterations, False, seeds, parameters))

    def while_loop(self, *arrays, condition, max_iterations, optimize=False, check_every=None, iteration=False):
        """Apply this state graph while the scalar condition holds, up to a limit.

        The loop runs on the device: the state arrays are uploaded once and
        updated in place, the condition is tested on the device, and the
        final state is downloaded once.

        Parameters
        ----------
        arrays : ndarray
            The initial state, one array per input of this graph (without
            the iteration input when ``iteration=True``).
        condition : Program
            A graph over the same inputs that returns one value; the loop
            continues while it is nonzero.
        max_iterations : int
            The most body applications, at most 16777216.
        optimize : bool
            Optimize the component graphs before running.
        check_every : int or None
            Iterations between two reads of the loop's status on the host.
            Larger values wait less on the device; up to ``check_every - 1``
            extra iterations may be computed after the stop and are
            discarded, including their writes to state tensors
            (:meth:`Session.state`), so the result is the same for every
            value. Above 1, the body must keep each state array's shape.
            None lets the loop choose from the body's cost.
        iteration : bool
            When true, this graph and the condition take one more input, a
            single value holding the number of iterations completed so far.

        Returns
        -------
        dict
            ``outputs`` (the final state), ``iterations`` (body applications)
            and ``stopped`` (whether the condition ended the loop).

        Examples
        --------
        >>> out = body.while_loop(x, condition=cond, max_iterations=100, check_every=8)
        >>> out["iterations"]
        """
        return _PROGRAM_CALL(self, "while_loop", (condition, None, arrays, max_iterations, optimize,
                                                  check_every, iteration))

    def decode(self, *arrays, n, state=None, unroll=None, iteration=False):
        """Generate ``n`` steps with this graph, on the device, in one call.

        The graph maps the current tokens (its first input, an ids input)
        to the next tokens, for example an embedding, the model's blocks and
        an argmax. It runs ``n`` times as a device loop: the tokens and the
        model's state tensors (:meth:`Session.state`) are updated in place,
        and the tokens of every step are recorded on the device and returned
        together.

        Parameters
        ----------
        arrays : ndarray
            The first tokens, one array per input of this graph (without the
            iteration input when ``iteration=True``).
        n : int
            The number of steps, at most 16777216.
        state : dict or None
            Values written into the session's state tensors before the first
            step, as ``{handle: array}``; None keeps the state they hold.
        unroll : int or None
            Steps enqueued between two reads of the loop's status on the
            host. The result is the same for every value. None lets the loop
            choose (a fixed step count reads almost only at the end).
        iteration : bool
            When true, this graph takes one more input, the number of steps
            completed so far (an integer when that input is an ids input).

        Returns
        -------
        dict
            ``tokens`` (one row per step: the tokens that step produced),
            ``outputs`` (the final value of every input) and ``iterations``.

        Examples
        --------
        >>> out = step.decode(np.array([[1]]), n=32)
        >>> out["tokens"].shape
        (32, 1)
        """
        return _PROGRAM_CALL(self, "decode", (arrays, n, unroll, iteration, state))

    def fit(self, *arrays, targets=None, optimizer, parameters=None, loss="mse",
            epochs=10, batch_size=32, shuffle=True, seed=0, huber_delta=1.0,
            tol=None, n_iter_no_change=5, source=None, steps=None, schedule=None, validation=None,
            validation_targets=None, validation_program=None, check_val_every_n_epoch=1):
        """Train this captured graph in one native call.

        Parameters
        ----------
        arrays : ndarray
            Input arrays in capture order, with equal sample counts on
            their first axis. Batching preserves the remaining dimensions.
            Omit them when ``source`` is given.
        targets : ndarray or None
            Targets for the chosen loss. Cross-entropy takes numeric class
            codes. With ``loss="output"``, omit targets and capture a scalar
            loss as the program's one output.
        optimizer : int
            Handle returned by the owning session's ``optimizer`` method.
            Its state and schedule continue across calls.
        parameters : sequence of int or None
            Captured parameter handles to update. None trains every
            captured parameter; specify a subset to keep constants frozen.
        loss : {'mse', 'mae', 'huber', 'bce_with_logits', 'cross_entropy', 'output'}
            Loss applied to the program's one output.
        epochs, batch_size : int
            Epoch count and maximum rows per batch.
        shuffle : bool
            Shuffle rows with the native seeded permutation each epoch.
        seed : int
            Seed of the row order; reuse it when continuing training.
        huber_delta : float
            Transition point for the Huber loss.
        tol : float or None
            Stopping criterion. When not None, training stops once the
            epoch loss has not fallen below the best loss so far minus
            ``tol`` for ``n_iter_no_change`` epochs in a row. None runs
            every epoch.
        n_iter_no_change : int
            Epochs without improvement before stopping, used with ``tol``.
        source : BatchSource or None
            Train on streamed batches read from disk instead of arrays: each
            program input reads the source field its ``inputs`` names, every
            batch padded to its own longest record. The batch size, order
            and shuffling are the source's: leave ``batch_size``,
            ``shuffle`` and ``seed`` above at their defaults (a value that
            differs from the source's is refused). Each epoch of the loss
            curve is the rest of one pass over the source. The source's
            position moves to the last batch trained.
        steps : int or None
            With ``source``, the most batches this call trains (it may stop
            within a pass); None trains ``epochs`` passes.
        schedule : tuple or None
            ``(parameter, start, end, warmup, unit)``: before each epoch
            (``unit='epoch'``) or each step (``unit='step'``) the one-value
            ``parameter`` is set to ``start + (end - start) * u / warmup``
            while ``u < warmup`` and to ``end`` after, ``u`` the optimizer's
            epochs or steps so far (a KL warm-up weight, for example). The
            parameter is not trained.
        validation : sequence of ndarray or None
            Held-out arrays, one per program input. Every
            ``check_val_every_n_epoch`` epochs the mean loss over them is
            recorded in ``validation_curve_``; with ``tol`` the stopping
            rule watches this loss instead of the training loss.
        validation_targets : ndarray or None
            Targets of the held-out rows for a named loss.
        validation_program : Program or None
            A program of the same session and inputs evaluated on the
            held-out rows instead of this one (an evaluation form without
            dropout, for example).
        check_val_every_n_epoch : int
            Epochs between validation passes (1 with ``tol``).

        Returns
        -------
        Program
            This model, with ``loss_curve_`` holding this call's epoch
            losses and ``n_iter_`` the epochs run (and ``validation_curve_``
            with ``validation``). Parameters and optimizer state stay in
            the session.

        Examples
        --------
        >>> opt = session.optimizer("adam", lr=0.01)
        >>> model.fit(X, targets=y, optimizer=opt, epochs=20)
        """
        return _PROGRAM_CALL(self, "fit", (None, None, arrays, targets,
            (optimizer, parameters, loss, epochs, batch_size, shuffle, seed, huber_delta, tol, n_iter_no_change),
            (source, steps),
            (schedule, validation, validation_targets, validation_program, check_val_every_n_epoch)))

    def fit_if(self, condition, otherwise, *arrays, targets=None, optimizer,
               parameters=None, loss="mse", epochs=10, batch_size=32,
               shuffle=True, seed=0, huber_delta=1.0, tol=None, n_iter_no_change=5):
        """Train the branch selected by a scalar predicate for each minibatch.

        Components belong to one session and accept the same input ranks and
        kinds. The predicate is discrete. Shared parameters have one optimizer
        state; parameters absent from the selected branch are unchanged.
        Returns this program with epoch losses and per-call branch counts.
        ``tol`` and ``n_iter_no_change`` stop training early as in :meth:`fit`.
        """
        return _PROGRAM_CALL(self, "fit_if", (condition, otherwise, arrays, targets,
            (optimizer, parameters, loss, epochs, batch_size, shuffle, seed, huber_delta, tol, n_iter_no_change),
            (None, None)))

    def partition(self, devices=(0,), *, stages=2, tensor_shards=1,
                  microbatches=2, optimizer, parameters=(), seed=0):
        """Partition captured operations and model state across native workers.

        ``stages`` and ``tensor_shards`` fix the logical graph; ``microbatches``
        fixes the pipeline and gradient order. Physical devices may change
        when restoring a checkpoint. Eligible matrix products split independent
        output columns; stage-owned parameters and moments stay on one device.
        """
        return _PROGRAM_CALL(self, "partition", (devices,
            (stages, tensor_shards, microbatches, optimizer, parameters, seed)))

    def distribute(self, devices=(0,), *, logical_shards=2, optimizer,
                   parameters=(), seed=0):
        """Copy this program into native workers with sharded optimizer state.

        Keep ``logical_shards`` unchanged when comparing physical topologies.
        ``optimizer`` is a session optimizer handle; its state is copied too.
        ``parameters`` lists trainable handles, or is empty to train every
        floating-point parameter. ``seed`` controls native row permutations.
        """
        return _PROGRAM_CALL(self, "distribute", (devices, (logical_shards, optimizer, parameters, seed)))

    def save_control(self, path, *, condition, otherwise=None, max_iterations=None,
                     optimizer=None, seed=0):
        """Save control components, shared parameters and optional optimizer state."""
        return _PROGRAM_CALL(self, "save_control", (path, condition, otherwise, max_iterations, optimizer, seed))

    def save_training(self, path, *, optimizer, source=None):
        """Write everything training needs to continue to ``path``, in one file.

        The file holds the graph, every parameter, the optimizer with its
        parameter groups, its schedule and every state (step counts and
        moments, which also key the dropout and scan masks of later steps),
        and, with ``source``, the source's position: the last batch that
        was trained, never a batch read ahead. :meth:`Session.load_training`
        restores it, in this process or a new one.

        What is saved and restored, exactly:

        - every optimizer :meth:`Session.optimizer` and
          :meth:`Session.param_group_optimizer` create: ``'sgd'`` (with
          or without momentum and Nesterov), ``'adam'``, ``'adamw'``,
          ``'rmsprop'`` (plain, with momentum, centered, and centered
          with momentum, which keeps three state buffers), ``'adagrad'``,
          ``'adamax'``, ``'nadam'`` and ``'lion'``, each with its
          settings, both gradient clips, and all of its state buffers and
          step counts for every parameter;
        - the ``'constant'``, ``'step'`` and ``'exponential'`` schedules
          with the epoch they stand at;
        - parameter groups: every group's settings and members;
        - with ``source``: its position, its data fingerprint, its
          ``seed``, ``batch_size``, ``bucket_batches`` and ``shuffle``,
          and its ``inputs`` and ``target`` fields. The source must be
          sealed (:meth:`BatchSource.seal`).

        Not saved: gradients (a checkpoint is taken between steps), the
        loss curve, and tensors that are not parameters of this program.
        The file is written beside ``path`` and moved over it when it is
        complete, so an interrupted save leaves the previous checkpoint at
        ``path`` intact.

        Parameters
        ----------
        path : str or path-like
            The checkpoint file to write.
        optimizer : int
            The session optimizer that trains this program.
        source : BatchSource or None
            The batch source the training reads, if any.

        Returns
        -------
        int
            The number of bytes written.

        Examples
        --------
        >>> program.fit(source=source, optimizer=opt, loss="output", steps=3)  # doctest: +SKIP
        >>> program.save_training("run.ckpt", optimizer=opt, source=source)  # doctest: +SKIP
        """
        return _PROGRAM_CALL(self, "save_training", (path, optimizer, source))

    def save(self, path, *, verify=True):
        """Write the program and its parameters' current values to ``path``,
        for :meth:`Session.load_program` on any install.

        With ``verify=True`` (the default), ``<path>.verify.json`` beside it
        records this install's report: the program run once on seeded
        inputs, with the digest of every input and output. On another
        install, ``python -m mojolearn verify-model <path>`` runs the saved
        program on the same inputs and checks that every output has the same
        bits. ``verify=False`` writes only the program file (and removes a
        report left by an earlier save to the same path), for checkpoints
        saved often during training.

        Example
        -------
        >>> program.save("model.mlp", verify=False)  # doctest: +SKIP
        """
        return _PROGRAM_CALL(self, "save", (path, verify))

    def free(self):
        """Release the program (its parameters stay session tensors)."""
        return _PROGRAM_CALL(self, "free", ())


class BatchSource:
    """Streamed, variable-sized training batches read from sharded files.

    The data is a directory in the ``mojolearn-batch-shards v1`` format:
    an ``index.txt`` whose first line is ``mojolearn-batch-shards v1`` and
    then one ``shard <stem>`` line per shard, and for each shard the NumPy
    files ``<stem>.steps.npy`` (float32, ``(total_steps, F)``: every
    record's steps, record after record), ``<stem>.offsets.npy`` (int64,
    ``(n + 1,)``: record ``r`` is ``steps[offsets[r]:offsets[r + 1]]``) and,
    optionally, ``<stem>.targets.npy`` (float32, ``(n, W)``). Write them
    with ``numpy.save``, then call :meth:`seal` once: it records each
    shard's content digest in ``index.txt``. A training checkpoint and a
    saved position are bound to those digests, so training resumes only
    on the data it was stopped on; they need a sealed directory.

    Each batch holds ``batch_size`` records (the last one of a pass may
    hold fewer) padded to the batch's own longest record. With
    ``bucket_batches`` greater than one, each window of ``batch_size *
    bucket_batches`` records is sorted by length before it is cut, so a
    batch holds records of similar length. With ``shuffle`` the records
    and then the batches are shuffled from ``seed`` each pass; the same
    seed gives the same batches on every device. The next batch is read
    while the current one trains.

    Parameters
    ----------
    path : str or path-like
        The shard directory.
    batch_size : int
        Records per batch.
    inputs : tuple of str, default ("steps", "lengths")
        The field each program input reads, in capture order:
        ``"steps"`` (B, L, F), zero past each record's length;
        ``"lengths"`` (B, 1) float32; ``"mask"`` (B, L) float32, 1 on a real
        step and 0 on padding; ``"targets"`` (B, W).
    target : {"targets", None}, default None
        The field a named loss of :meth:`Program.fit` compares with.
    shuffle : bool, default True
        Shuffle records and batches each pass.
    seed : int, default 0
        Seed of the shuffle.
    bucket_batches : int, default 1
        Batches per length-sorted window; 1 keeps the drawn order.

    Attributes
    ----------
    n_records, n_batches, n_features, max_length : int
        Records, batches per pass, F, and the longest record.
    target_width : int
        W, the words of each record's target row (0 without targets).
    sealed : bool
        Whether ``index.txt`` records the shards' content digests.

    Examples
    --------
    >>> source = BatchSource("shards/", batch_size=32, bucket_batches=8)  # doctest: +SKIP
    >>> program.fit(source=source, optimizer=opt, loss="output", epochs=2)  # doctest: +SKIP

    ``Sequential.fit(source=...)`` and the recurrent estimators' ``fit(source=...)`` and
    ``partial_fit(source=...)`` train on a source opened with ``inputs=("steps",)`` and ``target="targets"``.
    """

    def __init__(self, path, batch_size, *, inputs=("steps", "lengths"), target=None, shuffle=True, seed=0,
                 bucket_batches=1):
        return _BATCH_SOURCE_CALL("open", self, (path, batch_size, inputs, target, shuffle, seed, bucket_batches))

    @classmethod
    def seal(cls, path):
        """Record each shard's content digest in ``index.txt``.

        Call it once after the shards are written (and again after any of
        them is rewritten). Every shard file is read once; ``index.txt`` is
        replaced with the same shard lines, each ending in
        ``sha256:<digest>``. A source opened on a sealed directory carries
        the digests in its fingerprint, so :meth:`Program.save_training`,
        :meth:`Session.load_training` and :meth:`load_state_dict` refuse
        other data, including data with the same record lengths.

        Parameters
        ----------
        path : str or path-like
            The shard directory.

        Returns
        -------
        int
            The number of shards sealed.

        Examples
        --------
        >>> BatchSource.seal("shards/")  # doctest: +SKIP
        2
        """
        return _BATCH_SOURCE_CALL("seal", cls, (path,))

    def state_dict(self):
        """The position (the last batch trained), the data fingerprint, the settings that fix the batch order
        and the input and target fields."""
        return _BATCH_SOURCE_CALL("state_dict", self, ())

    def load_state_dict(self, state):
        """Continue from a :meth:`state_dict` taken on the same sealed data with the same settings and fields.

        Other data (also data with the same record lengths), another
        ``seed``, ``batch_size``, ``bucket_batches`` or ``shuffle``, and
        other ``inputs`` or ``target`` fields are each refused by name.
        """
        return _BATCH_SOURCE_CALL("load_state_dict", self, (state,))

    def next_records(self):
        """The record numbers, in row order, of the batch the next fit trains first."""
        return _BATCH_SOURCE_CALL("next_records", self, ())


# Import-time connection only; save never calls a Python layout/provenance helper.
from ._native_program_save_bridge import connect_program as _connect_program_save
_connect_program_save(Program, Session)
del _connect_program_save


# Distribution setup: resolve installed extension modules and CPU proxy
# attributes while importing this connector. Session construction and every
# later operation use cached native entries; no backend Python is called.
def _connect_session_mode(mode):
    return _connect_session_module(_backend.exact_host_module(_backend.binding("_mojolearn_x_sequence", mode)))


def _connect_session_module(module):
    # Import-time registration of common native provider/resource owner types.
    from ._native_host_owner import _binding
    _binding()
    # The exact compiled module, resolved once here: a session stores it as
    # `_b`, and native admission (`neural_descriptor_entry`, the device
    # provider's exact-module check) refuses the CPU `_HostBinding` facade
    # ("native provider requires an exact compiled module": every imported
    # program and Session on a CPU-only install, smoke 2026-11-15).
    distributed = _SimpleNamespace(
        ops_distributed_open=getattr(module, "ops_distributed_open", None),
        ops_distributed_load=getattr(module, "ops_distributed_load", None),
        ops_distributed_fit=getattr(module, "ops_distributed_fit", None),
        ops_distributed_run=getattr(module, "ops_distributed_run", None),
        ops_distributed_state=getattr(module, "ops_distributed_state", None),
        ops_distributed_residency=getattr(module, "ops_distributed_residency", None),
        ops_distributed_save=getattr(module, "ops_distributed_save", None),
        ops_distributed_close=getattr(module, "ops_distributed_close", None),
        ops_distributed_enter=getattr(module, "ops_distributed_enter", None),
        ops_distributed_exit=getattr(module, "ops_distributed_exit", None),
        ops_partitioned_open=getattr(module, "ops_partitioned_open", None),
        ops_partitioned_load=getattr(module, "ops_partitioned_load", None),
        ops_partitioned_fit=getattr(module, "ops_partitioned_fit", None),
        ops_partitioned_run=getattr(module, "ops_partitioned_run", None),
        ops_partitioned_state=getattr(module, "ops_partitioned_state", None),
        ops_partitioned_residency=getattr(module, "ops_partitioned_residency", None),
        ops_partitioned_save=getattr(module, "ops_partitioned_save", None),
        ops_partitioned_close=getattr(module, "ops_partitioned_close", None),
        ops_partitioned_enter=getattr(module, "ops_partitioned_enter", None),
        ops_partitioned_exit=getattr(module, "ops_partitioned_exit", None),
        ops_partitioned_profile=getattr(module, "ops_partitioned_profile", None),
    )
    result = _SimpleNamespace(
        binding=module, initialize=module.ops_session_initialize,
        numeric_mode=module.x_sequence_numeric_mode, open=module.ops_session_create,
        call=module.ops_session_call, execute=module.ops_program_execute,
        inspect=module.ops_program_inspect, control=module.ops_program_control,
        fit=module.ops_program_fit_native, distributed=distributed)
    from ._native_family_bridge import shared_context
    admission = shared_context()
    names = ("__dict__", "__getattribute__", "__getattr__", "__setattr__", "__delattr__")
    layout = tuple((name, vars(Session).get(name)) for name in names)  # glue: connect exact Session storage and attribute identities at import
    admission.update(ops_session_class=Session, ops_program_class=Program,
                     ops_connection_type=_SimpleNamespace, ops_session_layout=layout)
    result.native_module = module.model_native_api_v1.__self__
    result.public_provider = module.ops_session_public_connect(result.native_module)
    result.native_provider = result.initialize(None, None, None, result.native_module, None, admission)
    from ._native_program_save_bridge import connect_session
    connect_session(result)
    return result


_SESSION_CONNECTIONS = {}
# Both supported modes connect at import; a missing optional mode retains its
# exact refusal for the native initializer. The default remains selectable.
for _session_mode in ("identical", "fast"):
    try:
        _SESSION_CONNECTIONS[_session_mode] = _connect_session_mode(_session_mode)
    except (ImportError, ValueError, AttributeError) as _session_error:
        _SESSION_CONNECTIONS[_session_mode] = type(_session_error).__name__ + ": " + str(_session_error)

_session_connected = _SESSION_CONNECTIONS["identical"]
if isinstance(_session_connected, str):
    _session_connected = _SESSION_CONNECTIONS["fast"]
if isinstance(_session_connected, str):
    # Both connections failed. Preserve the required/default identical owner
    # error; an unavailable optional tier must not hide the missing owner.
    raise ImportError(_SESSION_CONNECTIONS["identical"])
_SESSION_INITIALIZE = _session_connected.initialize

# The CPU connection of `Session(device="cpu")`, connected once here beside
# the mode connections on an installation with a GPU set (the session
# initializer selects one connection per session, once, and every operation of
# the session and of its Programs runs through it). In a CPU-only process the
# mode connection already is the CPU one and nothing more is loaded. A host
# binary that is not built is kept as its refusal text, said when a
# `device="cpu"` session is opened.
if _backend.vendor() != "cpu":
    from ._native_family_bridge import shared_context as _session_shared_context
    try:
        _session_cpu = _connect_session_module(_backend.load_host_module("_mojolearn_x_sequence_host"))  # import-time: the CPU connection of device="cpu"
    except (ImportError, ValueError, AttributeError, TypeError, RuntimeError, OSError) as _session_error:
        _session_cpu = "ImportError: device='cpu' is not connected in this installation (" + type(_session_error).__name__ + ": " + str(_session_error) + ")"
    _session_shared_context()["ops_session_cpu_connection"] = _session_cpu
    del _session_shared_context, _session_cpu

_SESSION_CALL = _session_connected.call

_PROGRAM_CALL = _session_connected.binding.ops_program_public_call

# BatchSource's one entry, and the exact class every binding image admits (a fit refuses anything else).
from ._native_family_bridge import shared_context as _batch_source_context
_BATCH_SOURCE_CALL = _session_connected.binding.batch_source_call
for _connection in (*_SESSION_CONNECTIONS.values(), _batch_source_context().get("ops_session_cpu_connection")):  # import-time: connect each image
    if _connection is not None and not isinstance(_connection, str):
        _connection.binding.batch_source_call("connect", BatchSource, ())
del _batch_source_context

from ._distributed_program import _connect_owned_programs
# The CPU connection of `Session(device="cpu")` beside a GPU set connects its
# captured-program provider too: without it a CPU session's
# `Program.distribute` / `partition` found no provider for its image ("Session
# has no connected captured-program provider", ops-loss-fold-num-den cpu side
# on the L40S GPU install of main 3cd641b37e; lane gs-fix). A CPU-only process
# has no such record: its mode connection already is the CPU one.
from ._native_family_bridge import shared_context as _owned_program_context
_owned_program_cpu = _owned_program_context().get("ops_session_cpu_connection")  # glue: import-time connection record
_connect_owned_programs(dict(_SESSION_CONNECTIONS, **({"cpu": _owned_program_cpu} if _owned_program_cpu is not None else {})))  # glue: import-time provider registration of each connected image
del _connect_owned_programs, _owned_program_context, _owned_program_cpu
