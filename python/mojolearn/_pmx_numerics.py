# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Pharmacometrics numerics: matrix exponentials, compartment models and ODE solvers.

The public homes are :mod:`mojolearn.pharmacometrics` (``simulate``, ``expm``, ``expm_multiply``) and
:mod:`mojolearn.linalg` (``expm``, ``expm_multiply``); this private module holds the functions so that importing
either home loads this family's binding only when one of them is first touched.

`expm` is the matrix exponential of one matrix or a stack of matrices, computed by scaling
and squaring with a Pade approximant chosen as in ``scipy.linalg.expm``. `expm_multiply`
applies ``exp(t A)`` to a vector for one or many times, optionally with a constant input
(an infusion). `simulate` runs NONMEM-style dosing records (bolus, infusion, additional
doses, steady state, lag time, bioavailability, resets) through a closed-form
three-compartment model, an exact linear compartment model, or an ODE model integrated
with Dormand-Prince 5(4) (``'RK45'``) or variable-order BDF (``'BDF'``); every subject is
integrated independently and in parallel.

Computation is float32. In ``identical`` mode the results are the same bits on every
supported device.

Examples
--------
>>> import numpy as np
>>> from mojolearn import pharmacometrics as pmx
>>> pmx.expm(np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float32))
>>> r = pmx.simulate([0.0, 1.0, 4.0, 12.0], amt=[100.0, 0, 0, 0], model="three_compartment",
...                   params=[2.0, 10.0, 3.0, 20.0, 1.0, 40.0, 0.0])
>>> concentration = np.asarray(r.amounts)[:, 0] / 10.0
"""
from types import SimpleNamespace as _SimpleNamespace

# The operation words of `x_pkpd_call` (bindings/operation_names_pkpd.mojo PKPD_OPN_*): one literal table.
_PK_EXPM = 0
_PK_EXPM_MULTIPLY = 1
_PK_SIMULATE = 2


def expm(A, *, numeric_mode=None, device=None):
    """Matrix exponential.

    Follows ``scipy.linalg.expm``: scaling and squaring with a Pade approximant of degree
    3, 5, 7, 9 or 13 selected from the 1-norms of the powers of `A` (Al-Mohy and Higham,
    2009). A stack of matrices is computed in one call, one matrix per device thread.

    Parameters
    ----------
    A : array-like of shape (n, n) or (b, n, n)
        The matrix, or a stack of `b` matrices, converted to float32. Matrices up to
        17 x 17 are supported.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode; None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the
        CPU and 'gpu' requires a GPU installation.

    Returns
    -------
    Array of the shape of `A`, float32
        ``exp(A)`` for every matrix.

    Raises
    ------
    ValueError
        If `A` is not square, is larger than 17 x 17, or holds NaN or infinity.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import linalg
    >>> E = linalg.expm(np.array([[-0.5, 0.0], [0.5, -0.1]], dtype=np.float32))
    """
    return _NATIVE(None, _PK_EXPM, (A, numeric_mode, device), _NATIVE_CONTEXT)


def expm_multiply(A, B, start=None, stop=None, num=None, endpoint=None, traceA=None, *, t=None, u=None,
                  numeric_mode=None, device=None):
    """The action of the matrix exponential: ``exp(t A) @ B``.

    Follows ``scipy.sparse.linalg.expm_multiply`` for a vector `B`: with `start`, `stop`
    and `num` the result is computed at ``num`` evenly spaced times (``endpoint`` as in
    ``numpy.linspace``), otherwise at the time `t` (default 1) or at each time of a 1-D `t`.
    With a constant input `u`, the result is the solution of ``dx/dt = A x + u`` from
    ``x(0) = B``: ``exp(t A) B + (integral over [0, t] of exp(s A) ds) u``, the amounts of
    a linear compartment system during a zero-order infusion. Each time is computed exactly
    from ``x(0)`` by one exponential of the augmented matrix ``[[t A, t u], [0, 0]]``.

    Parameters
    ----------
    A : array-like of shape (n, n) or (b, n, n)
        The system matrix, or a stack of them, float32; n up to 16.
    B : array-like of shape (n,) or (b, n)
        The vector (initial state) for each matrix.
    start, stop : float, optional
        First and last time of an evenly spaced grid.
    num : int, optional
        Number of grid times.
    endpoint : bool, optional
        Whether `stop` is included (default True).
    traceA : float, optional
        Accepted for compatibility with SciPy; the result does not depend on it (the
        degree and scaling come from exact norms).
    t : float or array-like of shape (m,), optional
        The time, or the times, when no grid is given. Default 1.
    u : array-like of the shape of `B`, optional
        Constant input rate of each state. Default zero.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode; None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    Array, float32
        Shape ``(n,)`` for one matrix and one time, ``(m, n)`` for several times, with a
        leading ``b`` for a stack of matrices.

    Raises
    ------
    ValueError
        For mismatched shapes, a time grid given with `t`, an incomplete grid, or a
        non-finite result.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import linalg
    >>> K = np.array([[-1.0, 0.0], [1.0, -0.2]], dtype=np.float32)
    >>> x = linalg.expm_multiply(K, np.array([100.0, 0.0], dtype=np.float32), 0.0, 24.0, 25)
    """
    return _NATIVE(None, _PK_EXPM_MULTIPLY,
                   (A, B, start, stop, num, endpoint, traceA, t, u, numeric_mode, device), _NATIVE_CONTEXT)


def simulate(time, amt=None, *, id=None, evid=None, cmt=None, rate=None, ii=None, ss=None, addl=None,
             model="linear", route="iv", params=None, rate_matrix=None, terms=(), method=None,
             bioavailability=None, lag=None, modeled_rate=None, modeled_duration=None, initial=None,
             rtol=1e-3, atol=1e-6, max_step=float("inf"), first_step=None, dense_output=True,
             max_steps=100000, ss_rtol=1e-6, ss_atol=1e-9, max_ss_iter=1000, numeric_mode=None, device=None):
    """Simulate compartment amounts from NONMEM-style dosing and observation records.

    The records follow NONMEM's data conventions: one row per event, the rows of a subject
    together and in time order, a new subject wherever `id` changes. ``evid`` 0 is an
    observation, 1 a dose, 2 another event, 3 a reset (every amount zero, every infusion
    and pending dose cancelled) and 4 a reset followed by a dose. A dose puts `amt` into
    compartment `cmt` (1-based; 0 is compartment 1): ``rate`` 0 is a bolus, a positive rate
    a zero-order infusion, -1 the subject's `modeled_rate` and -2 its `modeled_duration`.
    ``addl`` additional doses follow every ``ii``. ``ss`` 1 resets the system and starts
    it at the steady state of the dose repeated every ``ii``; ``ss`` 2 adds that steady
    state to the current amounts. `bioavailability` scales a dose (an infusion's duration
    with a fixed rate, as NONMEM) and `lag` delays it.

    The returned amounts are the state at each record's time before that record's own
    action, so an observation sees doses of earlier records at the same time. Doses that
    arrive through a lag time or ``addl`` exactly at an observation's time are given after
    it. Dose and infusion times are hit exactly by every method.

    Models
    ------
    ``model='three_compartment'``
        The closed-form three-compartment model (NONMEM ADVAN11, or ADVAN12 with
        ``route='oral'``). `params` holds CL, V1, Q2, V2, Q3, V3 and KA (KA is read for the
        oral route). Compartments: 1 central and 2, 3 peripheral; with ``route='oral'``, 1
        depot, 2 central, 3 and 4 peripheral. Steady state is in closed form. With
        ``route='iv'`` the six values CL, V1, Q2, V2, Q3, V3 are accepted too.
    The models of :class:`NonlinearMixedEffects`
        ``'one_compartment'`` (CL, V), ``'one_compartment_oral'`` (KA, CL, V),
        ``'two_compartment'`` (CL, V1, Q, V2), ``'two_compartment_oral'`` (KA, CL, V1, Q, V2)
        and ``'three_compartment_oral'`` (KA, CL, V1, Q2, V2, Q3, V3), with `params` in the
        estimator's ``theta`` order and its compartments (an oral model: 1 depot, 2 central,
        then the peripheral ones; otherwise 1 central, then the peripheral ones). The one-
        and two-compartment models are solved exactly as the linear system of their rates
        (``method='expm'``, the default; ``'RK45'`` and ``'BDF'`` are accepted);
        ``'three_compartment_oral'`` is the closed form above with ``route='oral'``. The
        central concentration is the central amount divided by its volume.
    ``model='linear'``
        ``dx/dt = rate_matrix @ x + input + terms(x)``. `rate_matrix` is the n x n matrix
        of first-order rates (``rate_matrix[i, j]`` is the rate from compartment j into
        compartment i, with each compartment's total outflow on the diagonal). `terms`
        adds nonlinear processes, each a tuple ``(kind, indices, values)`` with 0-based
        state indices:

        - ``('michaelis_menten', (state,), (vmax, km, volume))``: elimination of
          ``vmax * C / (km + C)``, ``C = x[state] / volume``.
        - ``('indirect_response', (response, driver, type), (volume, kin, kout, emax,
          ec50, gamma))``: an indirect response model of type 1 to 4 (inhibition of
          production or loss, stimulation of production or loss) driven by
          ``C = x[driver] / volume`` through ``emax * C**gamma / (ec50**gamma + C**gamma)``.
        - ``('tmdd', (drug, target, complex), (kon, koff))``: target-mediated binding
          ``kon * drug * target - koff * complex``.
        - ``('zero_order', (state,), (k0,))``: constant production.
        - ``('transit', (first, target, count), (ktr,))``: a chain of `count` transit
          compartments starting at `first`, feeding `target`.

        Without terms the model is solved exactly by matrix exponentials
        (``method='expm'``); with terms it is integrated by ``'RK45'`` (the default) or
        ``'BDF'`` (stiff systems, analytic Jacobian). Steady state is found by repeating the
        dosing interval until two successive pre-dose states agree within `ss_rtol` and
        `ss_atol`.

    Parameters
    ----------
    time : array-like of shape (n_records,)
        Record times.
    amt, rate, ii : array-like of shape (n_records,), optional
        Dose amounts, infusion rates and dosing intervals. Default zero.
    id : array-like of int of shape (n_records,), optional
        Subject identifiers. Default: one subject.
    evid, cmt, ss, addl : array-like of int of shape (n_records,), optional
        Event types (default: 1 where `amt` is nonzero, else 0), compartments, steady-state
        flags and additional dose counts.
    model : {'linear', 'three_compartment', 'one_compartment', 'one_compartment_oral', \
'two_compartment', 'two_compartment_oral', 'three_compartment_oral'}, default 'linear'
        The structural model (see Models).
    route : {'iv', 'oral'}, default 'iv'
        The three-compartment model's route.
    params : array-like of shape (k,) or (n_subjects, k), optional
        The parameters of a named model (k = 7 for ``'three_compartment'``, or 6 with the
        IV route; otherwise the model's count in the estimator's order), shared or one row
        per subject.
    rate_matrix : array-like of shape (n, n) or (n_subjects, n, n), optional
        The linear model's rates; up to 16 states.
    terms : sequence of tuples, default ()
        Nonlinear processes of a linear model (see Models); each term's values have shape
        (k,) or (n_subjects, k). At most 8 terms.
    method : {None, 'analytic', 'expm', 'RK45', 'BDF'}, default None
        The solver; None picks 'analytic' for the three-compartment models, 'expm' for a
        one- or two-compartment model and for a linear model without terms, and 'RK45' with
        terms.
    bioavailability, lag, modeled_rate, modeled_duration, initial : array-like of shape
    (n,) or (n_subjects, n), optional
        Per compartment: fraction absorbed (default 1), lag time (default 0), the rate
        used by ``rate=-1`` and the duration used by ``rate=-2``, and the amounts at the
        first record (default 0).
    rtol, atol : float, default 1e-3, 1e-6
        Relative and absolute tolerances of 'RK45' and 'BDF', as ``scipy.integrate.solve_ivp``.
    max_step : float, default inf
        Largest step size.
    first_step : float or None, default None
        Initial step size of each integration piece; None chooses it as SciPy does.
    dense_output : bool, default True
        Read observations from each step's interpolant at exactly their time (True), or make
        every observation a breakpoint of the integration (False).
    max_steps : int, default 100000
        Largest number of steps per subject.
    ss_rtol, ss_atol : float, default 1e-6, 1e-9
        Convergence tolerances of the repeated-interval steady state.
    max_ss_iter : int, default 1000
        Largest number of dosing intervals tried for one steady state.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode; None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    result : namespace
        ``amounts`` (n_records, n) float32, the amount in every compartment at every
        record; ``subject_starts`` (n_subjects,) int32, each subject's first record;
        ``nfev``, ``njev``, ``nlu``, ``nsteps`` (n_subjects,) int32, the right-hand-side
        evaluations, Jacobian evaluations, LU factorizations and steps of each subject (zero
        for the exact methods).

    Raises
    ------
    ValueError
        For a malformed record (decreasing times within a subject, unknown EVID, CMT out of
        range, SS or ADDL without a positive II), invalid parameters, a steady state that
        does not converge, an integration that exceeds `max_steps`, or mismatched shapes. The
        message names the subject and the record.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import pharmacometrics as pmx
    >>> t = np.array([0.0, 0.0, 1.0, 2.0, 4.0, 8.0], dtype=np.float32)
    >>> K = np.array([[-1.2, 0.0], [1.2, -0.15]], dtype=np.float32)
    >>> r = pmx.simulate(t, amt=[100.0, 0, 0, 0, 0, 0], evid=[1, 0, 0, 0, 0, 0],
    ...                   rate_matrix=K, terms=[("michaelis_menten", (1,), (5.0, 2.0, 10.0))],
    ...                   method="BDF")
    >>> amounts = np.asarray(r.amounts)
    """
    return _NATIVE(None, _PK_SIMULATE,
                   (time, amt, id, evid, cmt, rate, ii, ss, addl, model, route, params, rate_matrix, terms, method,
                    bioavailability, lag, modeled_rate, modeled_duration, initial, rtol, atol, max_step, first_step,
                    dense_output, max_steps, ss_rtol, ss_atol, max_ss_iter, _SimpleNamespace, numeric_mode, device),
                   _NATIVE_CONTEXT)


# The compiled entry of this module's public functions: `x_pkpd_call` of the pkpd family's host binding
# (bindings/pkpd_family_door.mojo; the door bindings/pkpd_native_door.mojo), connected once at import, with the family
# owners' shared admission context. Each public function is one native call; the door selects the binding. Until
# lane audit-build (2026-11-29) these were `family_pk_*` names of the linalg door (`connect("linalg")`).
from . import _backend, _native_family_bridge  # noqa: E402


def _connect():
    # glue: once, at import: (the family's entry, the shared context); without the binary the module stays importable
    # and the entry raises the reason when called (as `connect()` did for this module before)
    from types import BuiltinFunctionType
    try:
        context = _native_family_bridge.shared_context()
        module = _backend.load_host_module("_mojolearn_pkpd_host")  # import-time: the family's host binding
        entry = module.x_pkpd_call
        if not isinstance(entry, BuiltinFunctionType):
            raise ImportError("mojolearn: _mojolearn_pkpd_host requires the compiled x_pkpd_call entry")
        return entry, context
    except ImportError as error:
        message = f"mojolearn: the pharmacometrics numerics need the compiled host binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
        return entry, {"family_unavailable": str(error)}


_NATIVE, _NATIVE_CONTEXT = _connect()
_native_family_bridge.connect_bindings("_mojolearn_pkpd")
from ._native_owner_lifetime import connect_owner_context as _connect_owner_context  # noqa: E402
_connect_owner_context(_NATIVE_CONTEXT)

__all__ = ["expm", "expm_multiply", "simulate"]
