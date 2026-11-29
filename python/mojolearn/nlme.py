# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Population nonlinear mixed-effects models (NONMEM-style estimation)."""

# lane nlme-1 (2026-11-29): the family's own module, door and binding
# (bindings/_mojolearn_nlme.mojo, bindings/_mojolearn_nlme_host.mojo,
# bindings/nlme_native_door.mojo, the Mojo tree nlme/). Every public method is
# one native call, `_NLME(self, operation, args, _CONTEXT)`; the constructor
# values are stored by the native owner and validated at fit. No other family
# connects through this module and this module connects no other family's
# door: its import loads its own binding and the shared admission context.

#: The native operation codes (bindings/nlme_native_door.mojo NLME_OP_*).
_OP_INITIALIZE, _OP_FIT, _OP_PREDICT, _OP_SIMULATE = 0, 1, 2, 3


def _connect():
    # glue: import-time connection of the compiled owner, once; an install
    # without the binding keeps the package importable and the first call
    # raises the reason
    from types import BuiltinFunctionType
    from . import _backend
    try:
        entry = _backend.binding("_mojolearn_nlme", "identical").nlme_native_call
    except (ImportError, AttributeError, ValueError, RuntimeError, TypeError, OSError) as error:
        message = f"mojolearn: NonlinearMixedEffects needs the compiled _mojolearn_nlme binding: {error}"

        def unavailable(*args):
            raise ModuleNotFoundError(message)
        return unavailable, {}
    if not isinstance(entry, BuiltinFunctionType):
        raise TypeError("NonlinearMixedEffects requires the compiled nlme_native_call entry")
    from ._native_classical_bridge import _state_context
    return entry, _state_context()


_NLME, _CONTEXT = _connect()


class NonlinearMixedEffects:
    """Population nonlinear mixed-effects model fitted by maximum likelihood.

    Estimates what NONMEM estimates for a population pharmacokinetic model:
    the fixed effects (THETA), the between-subject covariance of the random
    effects (OMEGA) and the residual error (SIGMA), by minimising the
    objective function value (OFV, -2 log likelihood without the constant
    n log 2 pi). It also returns the empirical Bayes estimates of each
    subject's random effects (ETA), standard errors from the covariance step,
    population and individual predictions, residuals and shrinkage.

    The structural model is one of a catalogue of closed-form linear
    compartment models; doses, infusions, additional doses and steady state
    are read from NONMEM-style data records. Every derivative is exact.

    Parameters
    ----------
    model : str, default='one_compartment'
        ``'one_compartment'`` (parameters CL, V), ``'one_compartment_oral'``
        (KA, CL, V), ``'two_compartment'`` (CL, V1, Q, V2) or
        ``'two_compartment_oral'`` (KA, CL, V1, Q, V2). Oral models dose
        into the depot (CMT 1) and may also dose the central compartment
        (CMT 2); observations are central concentrations. Bioavailability
        is 1 and there is no lag time.
    method : {'focei', 'foce', 'fo', 'laplace'}, default='focei'
        First-order conditional estimation with interaction, without
        interaction, first-order estimation, or the Laplace method (NONMEM's
        ``METHOD=COND LAPLACIAN INTERACTION``: the second-order approximation
        with the exact Hessian of each subject's objective in eta). Every
        method's gradient is exact.
    theta : sequence of float
        Initial typical values of the model's parameters, in the order
        above; each must be positive. Required.
    omega : sequence of float or 2-D array
        Initial OMEGA: one variance per random effect (a diagonal OMEGA), or
        a full symmetric positive definite matrix (a full block). Required.
    sigma : sequence of float
        Initial residual variances: one for ``'additive'`` or
        ``'proportional'`` error, two (additive, proportional) for
        ``'combined'``. Required.
    eta : sequence of str or None, default=None
        The parameters that carry a random effect, in OMEGA's order; None
        gives every parameter one.
    eta_model : str or sequence of str, default='exponential'
        How each random effect enters its parameter: ``'exponential'``
        (P = TV exp(eta)), ``'additive'`` (P = TV + eta) or
        ``'proportional'`` (P = TV (1 + eta)).
    error : {'proportional', 'additive', 'combined'}, default='proportional'
        Residual error model: variance sigma_add + sigma_prop f^2.
    covariates : sequence of tuples or None, default=None
        Covariate effects on typical values, each
        ``(parameter, column, kind, reference, initial)``: ``column`` indexes
        the ``COV`` array, ``kind`` is ``'power'`` ((x / ref) ** theta),
        ``'exponential'`` (exp(theta (x - ref))) or ``'linear'``
        (1 + theta (x - ref)). Each subject's first record supplies its
        covariates. At most eight.
    max_iter : int, default=200
        Maximum outer iterations.
    tol : float, default=1e-6
        Relative change of the OFV (on two consecutive iterations) at which
        estimation stops. The OFV is computed in float32 with compensated
        sums over records and subjects, so its resolution is about 1e-7 of
        each subject's terms; a tol below that cannot be reached.
    max_inner_iter : int, default=50
        Maximum Newton steps of each subject's random-effect search.
    covariance : bool, default=True
        Run the covariance step (standard errors of the estimates).
    covariance_matrix : {'sandwich', 'R', 'S'}, default='sandwich'
        The covariance step's form, as NONMEM's ``$COVARIANCE MATRIX=``:
        ``'sandwich'`` R^-1 S R^-1 (NONMEM's default; nlmixr2's ``'r,s'`` is
        accepted for it), ``'R'`` 2 R^-1 or ``'S'`` 4 S^-1, with R the Hessian
        of the OFV at the estimates and S the sum of the subjects' gradient
        cross products. R is the central difference of the exact gradient
        (step 0.01 max(1, |p|) on each internal parameter p). When the chosen
        matrix is not positive definite the step fails with NONMEM's message
        in ``covariance_message_`` and the standard errors are NaN.
    device : {None, 'gpu', 'cpu'}, default=None
        Where fit, predict and simulate run: None this installation's device,
        ``'gpu'`` the GPU (refused on a CPU-only installation), ``'cpu'`` the
        CPU (one task per subject across the cores). Both give the same bits.

    Attributes
    ----------
    theta_, covariate_theta_, sigma_ : Array of float64
        Final estimates (SIGMA as variances).
    omega_ : Array of float64, shape (n_eta, n_eta)
        Final OMEGA.
    theta_se_, covariate_theta_se_, omega_se_, sigma_se_ : Array of float64
        Standard errors (NaN when the covariance step fails or is off).
    covariance_ : Array of float64
        Covariance of the estimates, in the order THETA, covariate THETAs,
        OMEGA's parameters, SIGMA.
    covariance_ok_ : bool
    covariance_message_ : str
        Why the covariance step failed (NONMEM's words), or ``''``.
    correlation_ : Array of float64
        Correlation matrix of the estimates, in ``covariance_``'s order.
    covariance_eigenvalues_ : Array of float64
        Eigenvalues of ``correlation_``, ascending.
    condition_number_ : float
        Largest over smallest of those eigenvalues.
    ofv_ : float
        Objective function value at the estimates.
    converged_ : bool
    n_iter_, n_evaluations_ : int
    eta_ : Array of float32, shape (n_subjects, n_eta)
        Empirical Bayes estimates, one row per subject in ascending ID order.
    subject_ids_ : Array of float32
    pred_, ipred_, iwres_, cwres_ : Array of float32, one value per record
        Population and individual predictions, individual weighted and
        conditional weighted residuals (NaN on non-observation records).
    eta_shrinkage_ : Array of float64
    eps_shrinkage_ : float

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> ids = np.repeat(np.arange(1, 9), 5).astype(np.float32)
    >>> time = np.tile([0, 1, 2, 4, 8], 8).astype(np.float32)
    >>> amt = np.where(time == 0, 100, 0).astype(np.float32)
    >>> m = mojolearn.NonlinearMixedEffects(theta=[2.0, 20.0], omega=[0.1, 0.1], sigma=[0.01])
    >>> dv = m.simulate(ids, time, AMT=amt, seed=1)
    >>> theta = m.fit(ids, time, dv, AMT=amt).theta_
    """

    def __init__(self, model="one_compartment", *, method="focei", theta=None, omega=None, sigma=None, eta=None,
                 eta_model="exponential", error="proportional", covariates=None, max_iter=200, tol=1e-6,
                 max_inner_iter=50, covariance=True, covariance_matrix="sandwich", device=None):
        # Stored by the native owner; validated at fit.
        return _NLME(self, _OP_INITIALIZE, (model, method, theta, omega, sigma, eta, eta_model, error, covariates,
                                            max_iter, tol, max_inner_iter, covariance, covariance_matrix, device),
                    _CONTEXT)

    def fit(self, ID, TIME, DV, *, AMT=None, EVID=None, MDV=None, RATE=None, CMT=None, SS=None, II=None,
            ADDL=None, COV=None):
        """Estimate the model from NONMEM-style records.

        Records are grouped by ``ID`` and ordered by ``TIME`` (records with
        equal times keep their order). ``EVID`` 0 is an observation (unless
        ``MDV`` is 1), 1 a dose, 2 another event, 3 a reset, 4 a reset and
        dose; without ``EVID``, a record with ``AMT > 0`` is a dose. ``RATE``
        > 0 makes a dose an infusion of duration ``AMT / RATE``. ``SS`` 1 (or
        2, without reset) gives the steady state of doses every ``II``;
        ``ADDL`` adds that many further doses every ``II``.

        Parameters
        ----------
        ID, TIME, DV : array-like of shape (n_records,)
        AMT, EVID, MDV, RATE, CMT, SS, II, ADDL : array-like of shape (n_records,), optional
        COV : array-like of shape (n_records, n_covariates), optional

        Returns
        -------
        self
        """
        return _NLME(self, _OP_FIT, (ID, TIME, DV, AMT, EVID, MDV, RATE, CMT, SS, II, ADDL, COV), _CONTEXT)

    def predict(self, ID, TIME, *, AMT=None, EVID=None, MDV=None, RATE=None, CMT=None, SS=None, II=None,
                ADDL=None, COV=None, kind="ipred"):
        """Predicted concentration at every record.

        ``kind='ipred'`` uses each fitted subject's empirical Bayes estimates
        (a subject ID not in the fit gets eta = 0); ``kind='pred'`` the
        population prediction.

        Returns
        -------
        Array of float32, shape (n_records,)
        """
        return _NLME(self, _OP_PREDICT, (ID, TIME, AMT, EVID, MDV, RATE, CMT, SS, II, ADDL, COV, kind), _CONTEXT)

    def simulate(self, ID, TIME, *, AMT=None, EVID=None, MDV=None, RATE=None, CMT=None, SS=None, II=None,
                 ADDL=None, COV=None, seed=0, n_replicates=None):
        """Simulate observations from the model.

        Each subject's random effects are drawn from N(0, OMEGA) and each
        observation's residual from the error model, from ``seed``. Uses the
        fitted estimates when fitted, else the initial estimates.

        ``n_replicates`` simulates that many replicates of the whole data
        set at once (NONMEM's ``$SIMULATION NSUBPROBLEMS``), each subject of
        each replicate from its own random streams, so a replicate's values do
        not depend on how many replicates are drawn or where they run. The
        rows are what :func:`mojolearn.pharmacometrics.vpc` and
        :func:`mojolearn.pharmacometrics.npde` take as ``simulated`` (at the
        observation records).

        Returns
        -------
        Array of float32, shape (n_records,), or (n_replicates, n_records) when ``n_replicates`` is given
            Simulated DV of each observation record (NaN on other records).
            Replicate 0 equals the single simulation with the same ``seed``.
        """
        return _NLME(self, _OP_SIMULATE, (ID, TIME, AMT, EVID, MDV, RATE, CMT, SS, II, ADDL, COV, seed,
                                          n_replicates), _CONTEXT)
