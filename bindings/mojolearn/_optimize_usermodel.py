# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`mojolearn.optimize.UserObjective`: an objective the caller writes as a captured program (lane nf-usermodels).

Holds its argument only; `minimize` reads it in the family's one native call (the door
bindings/optimize_usermodel_door.mojo lowers the program there). Nothing here runs per call.
"""

# optimize/usermodel_objective.mojo OBJ_USER
_OBJ_USER = 4


class UserObjective:
    """An objective you write yourself, as a captured :mod:`mojolearn.ops` program, for :func:`minimize`.

    Build the objective with the operations of an inference :class:`mojolearn.ops.Session`, with the variables as
    the program's inputs and your data as the tensors it reads; capture it, save it, and pass it as ``fun``. It is
    evaluated on the device inside every problem of a batch (each row of ``x0`` a start), and its gradient (for
    ``'L-BFGS-B'``) is computed from the same program by reverse-mode differentiation: no Python function is called
    during the solve.

    The program may use ``add``, ``sub``, ``mul``, ``div``, ``pow``, ``minimum``, ``maximum``, ``scale``, ``exp``,
    ``log``, ``sqrt``, ``sigmoid``, ``tanh``, ``softplus``, ``abs``, ``sin``, ``cos``, ``reciprocal``, ``relu``,
    ``erf``, ``sum``, ``mean``, ``matmul``, ``transpose``, ``reshape``, ``full`` and ``detach`` on tensors of one or
    two dimensions, and must have one output holding one value.

    Parameters
    ----------
    program : str or os.PathLike, or tuple
        The path a captured program was saved to (:meth:`mojolearn.ops.Program.save`), or the program's record as a
        tuple ``(int_words, float_words, parameters)``. Its inputs (one to four) are the variables, in order and
        flattened (``x0`` holds their words concatenated); its output is the objective.

    Example
    -------
    >>> import numpy as np
    >>> from mojolearn import ops, optimize
    >>> with ops.Session() as s:
    ...     x = s.tensor(np.zeros(2, np.float32))
    ...     r = s.sub(x, s.tensor(np.array([1.0, -2.0], np.float32)))
    ...     f = s.sum(s.mul(r, r))
    ...     s.capture(inputs=[x], outputs=[f]).save("bowl.mlp")
    >>> res = optimize.minimize(optimize.UserObjective("bowl.mlp"), np.zeros(2, np.float32))
    >>> np.round(res.x, 3)
    array([ 1., -2.], dtype=float32)
    """
    _objective_kind = _OBJ_USER

    def __init__(self, program):
        self.program = program
