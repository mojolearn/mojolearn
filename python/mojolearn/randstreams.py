# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Counter-based random streams and quasi-random sequences (lane nf-randstreams, 2026-12-01).

Every method is one native call of the family's entry (`_randstreams_door.py`, bindings/randstreams_door.mojo);
the draws run on the device or the host cores from the same bodies (randstreams/stream.mojo, randstreams/qmc.mojo).
"""
from ._randstreams_door import (CALL as _CALL, CONTEXT as _CONTEXT, STREAM_INIT, DRAW, INTEGERS, PERMUTATION,
                                STATE, LOAD_STATE, QMC_INIT, QMC_RANDOM, QMC_BASE2, QMC_RESET, QMC_FORWARD,
                                UNIFORM, NORMAL, EXPONENTIAL, GAMMA, SOBOL, HALTON)

__all__ = ["RandomStream", "Sobol", "Halton"]


class RandomStream(object):
    """A seeded counter-based random stream with NumPy ``Generator`` methods.

    Every value is a function of (seed, stream, call number, element index) only: the same calls give the same
    bits on every device, whatever the thread count. In `identical` mode, Mojolearn returns the same bits on Apple,
    NVIDIA and AMD GPUs. The generator is Philox4x32-10; each method call draws from its own sub-stream, so calls
    never share random words. Floating results are float32; `integers` and `permutation` return int64.

    Parameters
    ----------
    seed : int, default 0
        Seed in [0, 2**64). None means 0.
    stream : int, default 0
        Stream id in [0, 2**32): streams with the same seed are independent.
    device : {None, 'gpu', 'cpu'}, default None
        Where the draws run: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same values.

    Examples
    --------
    >>> import mojolearn
    >>> rs = mojolearn.RandomStream(42)
    >>> x = rs.normal(0.0, 1.0, size=(1000, 3))
    >>> k = rs.integers(0, 10, size=5)
    """

    def __init__(self, seed=0, stream=0, *, device=None):
        _CALL(STREAM_INIT, (self, seed, stream, device), _CONTEXT)

    def random(self, size=None):
        """Uniform floats in [0, 1).

        Parameters
        ----------
        size : int or tuple of ints, optional
            Output shape. None returns one Python float.

        Returns
        -------
        Array of float32, or float
        """
        return _CALL(DRAW, (self, UNIFORM, size, 0.0, 1.0), _CONTEXT)

    def uniform(self, low=0.0, high=1.0, size=None):
        """Uniform floats in [low, high).

        The value is ``low + u * (high - low)`` with one rounding, u a 24-bit uniform in [0, 1); as in NumPy, the
        upper end can be reached by that rounding.

        Parameters
        ----------
        low, high : float, default 0.0 and 1.0
        size : int or tuple of ints, optional

        Returns
        -------
        Array of float32, or float
        """
        return _CALL(DRAW, (self, UNIFORM, size, low, high), _CONTEXT)

    def normal(self, loc=0.0, scale=1.0, size=None):
        """Normal (Gaussian) floats with mean `loc` and standard deviation `scale`.

        The standard normal is the Box-Muller transform of two stream words (its cosine branch).

        Parameters
        ----------
        loc : float, default 0.0
        scale : float, default 1.0
            Non-negative.
        size : int or tuple of ints, optional

        Returns
        -------
        Array of float32, or float
        """
        return _CALL(DRAW, (self, NORMAL, size, loc, scale), _CONTEXT)

    def standard_normal(self, size=None):
        """Standard normal floats: ``normal(0.0, 1.0, size)``."""
        return _CALL(DRAW, (self, NORMAL, size, 0.0, 1.0), _CONTEXT)

    def exponential(self, scale=1.0, size=None):
        """Exponential floats with mean `scale`: ``-log(u) * scale``, u uniform in (0, 1].

        Parameters
        ----------
        scale : float, default 1.0
            Non-negative.
        size : int or tuple of ints, optional

        Returns
        -------
        Array of float32, or float
        """
        return _CALL(DRAW, (self, EXPONENTIAL, size, scale, None), _CONTEXT)

    def standard_exponential(self, size=None):
        """Exponential floats with mean 1: ``exponential(1.0, size)``."""
        return _CALL(DRAW, (self, EXPONENTIAL, size, 1.0, None), _CONTEXT)

    def gamma(self, shape, scale=1.0, size=None):
        """Gamma floats with shape `shape` and scale `scale` (mean ``shape * scale``).

        Drawn by Marsaglia and Tsang's method (shape below 1 by its boost).

        Parameters
        ----------
        shape : float
            Non-negative; 0 gives 0.
        scale : float, default 1.0
            Non-negative.
        size : int or tuple of ints, optional

        Returns
        -------
        Array of float32, or float
        """
        return _CALL(DRAW, (self, GAMMA, size, shape, scale), _CONTEXT)

    def standard_gamma(self, shape, size=None):
        """Gamma floats with scale 1: ``gamma(shape, 1.0, size)``."""
        return _CALL(DRAW, (self, GAMMA, size, shape, 1.0), _CONTEXT)

    def integers(self, low, high=None, size=None, dtype="int64", endpoint=False):
        """Uniform integers in [low, high), or [low, high] with ``endpoint=True``.

        Parameters
        ----------
        low : int
            Lowest value; with `high` None the values are in [0, low).
        high : int, optional
        size : int or tuple of ints, optional
        dtype : 'int64', default 'int64'
            Only int64 is drawn; convert the result for another type.
        endpoint : bool, default False
            Include `high`.

        Returns
        -------
        Array of int64, or int
            ``high - low`` is at most 2**32.

        Examples
        --------
        >>> import mojolearn
        >>> mojolearn.RandomStream(0).integers(1, 7, size=3).shape
        (3,)
        """
        return _CALL(INTEGERS, (self, low, high, size, dtype, endpoint), _CONTEXT)

    def permutation(self, x):
        """A random permutation of ``range(x)``.

        Parameters
        ----------
        x : int
            Length, at most 2**32. To shuffle an array ``a``, index it: ``a[rs.permutation(len(a))]``.

        Returns
        -------
        Array of int64
        """
        return _CALL(PERMUTATION, (self, x), _CONTEXT)

    def state_dict(self):
        """Return the stream state as ``{'seed': int, 'stream': int, 'counter': int}``."""
        return _CALL(STATE, (self,), _CONTEXT)

    def load_state_dict(self, state):
        """Restore a state from `state_dict`; the next call draws what it would have drawn then."""
        return _CALL(LOAD_STATE, (self, state), _CONTEXT)


class Sobol(object):
    """Sobol' low-discrepancy points in [0, 1)^d, as ``scipy.stats.qmc.Sobol``.

    Point i is a function of i only, in Gray-code order. With ``scramble=True`` the points are scrambled by a
    random linear matrix scramble and a digital shift drawn from `seed`. In `identical` mode, Mojolearn returns
    the same bits on Apple, NVIDIA and AMD GPUs. Points are float32 (24 bits of the 32-bit point).

    Parameters
    ----------
    d : int
        Dimension, 1 to 37.
    scramble : bool, default True
    bits : int or None, default None
        32 (None means 32).
    optimization : None, default None
        Only None.
    seed : int, default None
        Scrambling seed in [0, 2**64); None means 0.
    device : {None, 'gpu', 'cpu'}, default None
        Where the points are computed.

    Examples
    --------
    >>> import mojolearn
    >>> s = mojolearn.Sobol(2, seed=7)
    >>> s.random_base2(3).shape
    (8, 2)
    """

    def __init__(self, d, *, scramble=True, bits=None, optimization=None, seed=None, device=None):
        _CALL(QMC_INIT, (self, SOBOL, d, scramble, seed, device, bits, optimization), _CONTEXT)

    def random(self, n=1):
        """The next `n` points, an (n, d) Array of float32."""
        return _CALL(QMC_RANDOM, (self, n), _CONTEXT)

    def random_base2(self, m):
        """The next ``2**m`` points; the total drawn must stay a power of two."""
        return _CALL(QMC_BASE2, (self, m), _CONTEXT)

    def reset(self):
        """Return to the first point; returns self."""
        return _CALL(QMC_RESET, (self,), _CONTEXT)

    def fast_forward(self, n):
        """Skip `n` points; returns self."""
        return _CALL(QMC_FORWARD, (self, n), _CONTEXT)


class Halton(object):
    """Halton low-discrepancy points in [0, 1)^d, as ``scipy.stats.qmc.Halton``.

    Dimension j is the radical inverse of the point index in the j-th prime base. With ``scramble=True`` each
    digit is scrambled by a random linear map drawn from `seed`. In `identical` mode, Mojolearn returns the same
    bits on Apple, NVIDIA and AMD GPUs. Points are float32.

    Parameters
    ----------
    d : int
        Dimension, 1 to 10000.
    scramble : bool, default True
    optimization : None, default None
        Only None.
    seed : int, default None
        Scrambling seed in [0, 2**64); None means 0.
    device : {None, 'gpu', 'cpu'}, default None
        Where the points are computed.

    Examples
    --------
    >>> import mojolearn
    >>> mojolearn.Halton(3, scramble=False).random(4).shape
    (4, 3)
    """

    def __init__(self, d, *, scramble=True, optimization=None, seed=None, device=None):
        _CALL(QMC_INIT, (self, HALTON, d, scramble, seed, device, None, optimization), _CONTEXT)

    def random(self, n=1):
        """The next `n` points, an (n, d) Array of float32."""
        return _CALL(QMC_RANDOM, (self, n), _CONTEXT)

    def reset(self):
        """Return to the first point; returns self."""
        return _CALL(QMC_RESET, (self,), _CONTEXT)

    def fast_forward(self, n):
        """Skip `n` points; returns self."""
        return _CALL(QMC_FORWARD, (self, n), _CONTEXT)
