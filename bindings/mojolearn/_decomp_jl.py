# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""johnson_lindenstrauss_min_dim and the import-time connection of its native owner
(bindings/jl_native_pack.mojo).

Moved whole out of `_expansion_decomp.py` (lane py-algo-b3, 2026-11-28); `_expansion_decomp` and
`mojolearn.johnson_lindenstrauss_min_dim` still name this function.
"""

__all__ = ["johnson_lindenstrauss_min_dim"]


def johnson_lindenstrauss_min_dim(n_samples, *, eps=0.1):
    """Minimum dimension for a random projection that keeps distances within eps.

    Follows scikit-learn's ``johnson_lindenstrauss_min_dim`` for a single
    ``n_samples`` and ``eps`` (scalars only): ``4 log(n_samples) /
    (eps**2 / 2 - eps**3 / 3)``, truncated to an int.

    Parameters
    ----------
    n_samples : int
        Number of samples; must be greater than zero.
    eps : float, default 0.1
        Maximum distortion, strictly between 0 and 1.

    Returns
    -------
    int

    Raises
    ------
    ValueError
        If ``eps`` is not in (0, 1) or ``n_samples`` is not positive.

    Examples
    --------
    >>> import mojolearn
    >>> d = mojolearn.johnson_lindenstrauss_min_dim(1000, eps=0.5)
    """
    # DEVIATION 6900: eps ** 2, eps ** 3 correctly rounded and the pinned log,
    # not the platform pow / log (a host's last bit can move the floor), in
    # the compiled owner (bindings/jl_native_pack.mojo)
    return _JL_CALL(None, "min_dim", (n_samples, eps), _JL_CONTEXT)


# The compiled johnson_lindenstrauss_min_dim owner.
from . import _native_jl_bridge  # noqa: E402
_JL_CALL, _JL_CONTEXT = _native_jl_bridge.connect_public()
