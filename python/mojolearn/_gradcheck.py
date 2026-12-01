# SPDX-License-Identifier: Apache-2.0
"""`mojolearn.ops.gradcheck`: check a user-defined backward rule."""
# A developer testing tool, like `torch.autograd.gradcheck`. The whole check is one native call
# (autograd/nn_gradcheck.mojo through the Session door, operation "gradcheck"): the custom operation's recorded
# backward, the seeded upstream gradient and directions, the forward replays, the comparisons and the message run
# in Mojo. This module opens the recording session that selects the numeric mode and device, makes the call and
# raises GradcheckError with the native message (UNPACK / PACK only).
__all__ = ["gradcheck", "GradcheckError"]


class GradcheckError(RuntimeError):
    """Raised by :func:`gradcheck` when a backward rule disagrees.

    Attributes
    ----------
    mismatches : list of dict
        One entry per input that disagrees: ``input`` (its position among the
        forward program's inputs), ``shape``, ``difference``, ``tolerance``
        and ``agrees``; against the finite difference also ``analytical`` and
        ``numerical``, against an expected rule also ``expected_max`` (the
        largest ``|expected|``) and ``worst`` (the flat position of the element
        furthest beyond the tolerance).
    """

    def __init__(self, message, mismatches):
        super().__init__(message)
        self.mismatches = mismatches


def gradcheck(forward, backward, inputs, *, saved=(), outputs=None, expected=None, eps=5e-3,
              atol=1e-5, rtol=1e-2, seed=0, raise_exception=True, numeric_mode=None, device=None):
    """Check a backward rule for :meth:`Session.custom_op` against its forward.

    Like ``torch.autograd.gradcheck(..., fast_mode=True)``: a random upstream
    gradient ``v`` (standard normal, so neither 1 nor constant) is applied to
    the operation's outputs, the rule's vector-Jacobian product ``J^T v`` is
    computed with :meth:`Session.backward` exactly as in training, and for each
    input ``x_i`` it is compared, along a random direction ``d_i`` (uniform in
    ``[-1, 1]``), with the central difference of the forward::

        numerical_i  = (L(x_i + eps * d_i) - L(x_i - eps * d_i)) / (2 * eps)
        analytical_i = sum((J_i^T v) * d_i),   where L(x) = sum(v * forward(x))

    the other inputs held fixed. Input ``i`` agrees when
    ``|analytical_i - numerical_i| <= atol + rtol * max(|analytical_i|, |numerical_i|) + noise``,
    where ``noise = (2 + ceil(log2(n))) * 2**-24 * sum(|v * y|) / eps`` bounds the
    float32 rounding of the two forward evaluations (``n`` output elements).
    Every input is checked, and an error names each one that disagrees and by
    how much. The upstream gradient and the directions are drawn on the device
    from ``seed``, so a check gives the same numbers on every device.

    For a deliberate surrogate gradient (a straight-through estimator,
    gradient reversal), whose rule is not the derivative of the forward, pass
    the rule you intend as ``expected``: the rule's gradients are then compared
    elementwise with it, ``|rule - expected| <= atol + rtol * |expected|``,
    instead of with the finite difference.

    Parameters
    ----------
    forward, backward : Program
        The two programs, as passed to :meth:`Session.custom_op`.
    inputs : sequence of ndarray
        One array per input of ``forward``, of its captured rank (an integer
        array for an input made with :meth:`Session.ids`, which takes no
        gradient and is not checked), accepted as :meth:`Session.tensor`
        accepts it. Choose values where the forward is
        smooth: a finite difference across a kink or a jump disagrees with
        any rule.
    saved, outputs
        As in :meth:`Session.custom_op`.
    expected : Program or None, default None
        ``(x_0, ..., x_{n-1}, grad_y_0, ..., grad_y_{m-1}) -> (grad_x, ...)``:
        the inputs and the incoming gradient of each returned output, giving
        one gradient per float input, in input order. None checks against the
        finite difference.
    eps : float, default 5e-3
        The finite-difference step, near the cube root of float32's machine
        epsilon (the step that balances truncation and rounding for inputs of
        order 1). Scale it with your inputs' magnitude. It must be positive.
    atol, rtol : float, default 1e-5 and 1e-2
        The absolute and relative tolerances above. float32 central
        differences agree to about three significant digits, so ``rtol`` is
        much larger than the float64 default of PyTorch's gradcheck.
    seed : int, default 0
        Seed of the upstream gradient and the directions.
    raise_exception : bool, default True
        Raise :class:`GradcheckError` on a disagreement; with False, return
        False instead.
    numeric_mode, device
        As in :class:`Session`.

    Returns
    -------
    bool
        True when every input agrees.

    Example
    -------
    ``MyTanh`` (forward ``y = tanh(x)`` saving ``y``, backward
    ``grad_y * (1 - y * y)``) passes:

    >>> import numpy as np
    >>> from mojolearn import ops
    >>> zeros = np.zeros((4, 3), np.float32)
    >>> with ops.Session() as cap:
    ...     x = cap.tensor(zeros)
    ...     forward = cap.capture(inputs=[x], outputs=[cap.tanh(x)])
    ...     y, grad_y = cap.tensor(zeros), cap.tensor(zeros)
    ...     dx = cap.mul(grad_y, cap.sub(cap.full((1, 1), 1.0), cap.mul(y, y)))
    ...     backward = cap.capture(inputs=[y, grad_y], outputs=[dx])
    ...     x0 = np.random.default_rng(0).standard_normal((4, 3)).astype(np.float32)
    ...     ops.gradcheck(forward, backward, [x0], saved=[0])
    True
    """
    passed, message, mismatches, _ = _gradcheck_call(
        forward, backward, inputs, saved, outputs, expected, eps, atol, rtol, seed, numeric_mode, device)
    if passed:
        return True
    if not raise_exception:
        return False
    raise GradcheckError(message, mismatches)


def _gradcheck_call(forward, backward, inputs, saved, outputs, expected, eps, atol, rtol, seed, numeric_mode,
                    device):
    """The one native call: ``(passed, message, mismatches, entries)``, ``entries`` one dict per float input
    (the dicts of :class:`GradcheckError`'s ``mismatches`` plus ``agrees``). The verify lane reads ``entries``."""
    from .ops import Session, _SESSION_CALL
    with Session(record=True, numeric_mode=numeric_mode, device=device) as s:
        return _SESSION_CALL(s, "gradcheck", (forward, backward, inputs, saved, outputs, expected, eps, atol, rtol,
                                              seed))
