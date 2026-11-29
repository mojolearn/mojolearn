# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Population nonlinear mixed-effects models (NONMEM-style estimation).

The public home is :mod:`mojolearn.pharmacometrics` (``NonlinearMixedEffects``); this private module holds the
class so that importing the diagnostics or the simulator does not load the estimator's binding.
"""

# lane pkpd-unify-1 (2026-11-29): was python/mojolearn/nlme.py (`mojolearn.nlme`, removed: unreleased); the class is
# reached as `mojolearn.pharmacometrics.NonlinearMixedEffects` (and `mojolearn.NonlinearMixedEffects`).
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
        (KA, CL, V), ``'two_compartment'`` (CL, V1, Q, V2),
        ``'two_compartment_oral'`` (KA, CL, V1, Q, V2), ``'three_compartment'``
        (CL, V1, Q2, V2, Q3, V3; NONMEM's ADVAN11) or
        ``'three_compartment_oral'`` (KA, CL, V1, Q2, V2, Q3, V3; ADVAN12).
        Oral models dose into the depot (CMT 1) and may also dose the central
        compartment (CMT 2); observations are central concentrations.
        Bioavailability is 1 and there is no lag time. At most 30 parameters
        are estimated in all (THETA, covariate effects, OMEGA and SIGMA).
    method : {'focei', 'foce', 'fo', 'laplace', 'saem'}, default='focei'
        First-order conditional estimation with interaction, without
        interaction, first-order estimation, the Laplace method (NONMEM's
        ``METHOD=COND LAPLACIAN INTERACTION``: the second-order approximation
        with the exact Hessian of each subject's objective in eta), or
        stochastic approximation EM (SAEM, the method of Monolix and saemix;
        see Notes). Every method's gradient is exact.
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
        Maximum outer iterations (FO, FOCE, FOCEI).
    tol : float, default=1e-6
        Relative change of the OFV (on two consecutive iterations) at which
        estimation stops (FO, FOCE, FOCEI, Laplace). The OFV is computed in
        float32 with compensated sums over records and subjects, so its
        resolution is about 1e-7 of each subject's terms; a tol below that
        cannot be reached.
    max_inner_iter : int, default=50
        Maximum Newton steps of each subject's random-effect search (also the
        search for the conditional modes after SAEM).
    covariance : bool, default=True
        Run the covariance step (standard errors of the estimates; with SAEM,
        from the stochastic approximation of the Fisher information and by
        linearisation).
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
    n_burn : int, default=5
        SAEM: iterations of the simulation step alone before any parameter
        moves [saemix ``nbiter.burn``]. This and the parameters after it are
        read only when ``method='saem'``; the names in brackets are those of
        the R package saemix and of Monolix, and the defaults are saemix's.
    n_exploratory : int, default=300
        Exploratory iterations, K1 [saemix ``nbiter.saemix[1]``, Monolix
        ``nbExploratoryIterations``, whose default is 500].
    n_smoothing : int, default=100
        Smoothing iterations, K2 [saemix ``nbiter.saemix[2]``, Monolix
        ``nbSmoothingIterations``, whose default is 200].
    exploratory_alpha : float, default=0.0
        The step size of the j-th exploratory iteration is ``1 / j**alpha``
        (1 by default) [Monolix ``exploratoryAlpha``].
    smoothing_alpha : float, default=1.0
        The step size of the j-th smoothing iteration is ``1 / j**alpha``, in
        (0, 1] [Monolix ``smoothingAlpha``, whose default is 0.7; saemix uses
        1].
    simulated_annealing : bool, default=True
        Keep the variances large in the first iterations [Monolix
        ``simulatedAnnealing``].
    n_annealing : int or None, default=None
        Iterations with simulated annealing after the burn-in; None is half of
        ``n_exploratory`` [saemix ``nbiter.sa``].
    annealing_factor : float, default=0.97
        During annealing each OMEGA variance and the residual standard
        deviation are at least this factor times their previous value
        [saemix ``alpha.sa``; Monolix ``tauOmega``, ``tauErrorModel``, 0.95].
    n_chains : int, default=1
        MCMC chains per subject [saemix ``nb.chains``].
    n_kernel_iter : tuple of three int, default=(2, 2, 2)
        Per iteration: draws from the prior, sweeps of the one-component
        random walk and passes of the block random walk [saemix
        ``nbiter.mcmc``].
    target_acceptance : float, default=0.4
        Acceptance rate the random-walk scales adapt to [saemix
        ``proba.mcmc``].
    rw_step : float, default=0.4
        Adaptation rate of the random-walk scales [saemix ``stepsize.rw``].
    rw_init : float, default=0.5
        Initial random-walk scale, as a fraction of each random effect's
        standard deviation [saemix ``rw.init``].
    optimization_iter : int, default=20
        Iterations of the numerical M-step (parameters without a closed form:
        see Notes) [Monolix ``optimizationIterations``].
    optimization_tol : float, default=1e-4
        Tolerance of the numerical M-step [Monolix ``optimizationTolerance``].
    n_fim_iter : int, default=200
        Simulation steps at the estimate for the conditional distributions of
        the random effects and the stochastic approximation of the Fisher
        information [Monolix standard-error iterations].
    n_is_samples : int, default=5000
        Importance samples per subject for the log-likelihood [saemix
        ``nmc.is``].
    is_df : int, default=4
        Degrees of freedom of the Student t proposal of importance sampling
        [saemix ``nu.is``].
    seed : int, default=23456
        Seed of every random draw of the fit [saemix ``seed``]: the result does
        not depend on the number of cores or on the device.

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
        Why the covariance step failed (NONMEM's words), or ``''``; with SAEM,
        when the stochastic-approximation Fisher information is not positive
        definite.
    correlation_ : Array of float64
        Correlation matrix of the estimates, in ``covariance_``'s order.
    covariance_eigenvalues_ : Array of float64
        Eigenvalues of ``correlation_``, ascending.
    condition_number_ : float
        Largest over smallest of those eigenvalues.
    ofv_ : float
        Objective function value at the estimates.
    loglik_, aic_, bic_ : float
        The log-likelihood with its constant, ``-(ofv_ + N log 2 pi) / 2``
        with N the observations, and AIC ``-2 loglik_ + 2 p`` and BIC
        ``-2 loglik_ + p log N`` with p the estimated parameters (what
        nlmixr2 prints as Log-likelihood, AIC and BIC beside its OBJF). With
        SAEM, ``loglik_`` is ``loglik_is_``.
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
    loglik_is_, loglik_lin_ : float
        SAEM only: the log-likelihood by importance sampling and by
        linearisation (with their constants). ``ofv_`` is the importance
        sampling -2 log-likelihood without n log 2 pi.
    ofv_lin_ : float
        SAEM only: the FOCEI objective at the SAEM estimates.
    covariance_lin_, se_lin_ : Array of float64
        SAEM only: the covariance and standard errors by linearisation (the
        FOCEI S matrix at the estimates), in the order of ``covariance_``;
        ``covariance_`` and the ``*_se_`` attributes are those of the
        stochastic approximation.
    covariance_lin_ok_ : bool
    cond_mean_eta_, cond_var_eta_ : Array of float32, shape (n_subjects, n_eta)
        SAEM only: the conditional mean and variance of each subject's random
        effects; ``eta_`` holds the conditional modes.
    history_ : Array of float64, shape (n_iter, n_parameters)
        SAEM only: the estimates after each iteration, in the order of
        ``covariance_``.

    Notes
    -----
    SAEM alternates a simulation step (Metropolis-Hastings kernels for each
    subject and chain: draws from the prior, a random walk of one random
    effect at a time and of blocks of them, with adaptive scales) with a
    stochastic approximation of the sufficient statistics and a maximisation
    step. The fixed effects of parameters with exponential random effects and
    their power or exponential covariate effects, OMEGA and an additive or
    proportional SIGMA have closed forms; the other parameters (fixed effects
    without a random effect or with an additive or proportional one, linear
    covariate effects, a combined error) are maximised numerically on the
    complete-data likelihood at each iteration. All arithmetic is float32
    with one fixed order of every sum, so the same seed gives the same bits
    on every device.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.pharmacometrics import NonlinearMixedEffects
    >>> ids = np.repeat(np.arange(1, 9), 5).astype(np.float32)
    >>> time = np.tile([0, 1, 2, 4, 8], 8).astype(np.float32)
    >>> amt = np.where(time == 0, 100, 0).astype(np.float32)
    >>> m = NonlinearMixedEffects(theta=[2.0, 20.0], omega=[0.1, 0.1], sigma=[0.01])
    >>> dv = m.simulate(ids, time, AMT=amt, seed=1)
    >>> theta = m.fit(ids, time, dv, AMT=amt).theta_
    >>> s = NonlinearMixedEffects(method="saem", theta=[2.0, 20.0], omega=[0.1, 0.1], sigma=[0.01],
    ...                           n_exploratory=100, n_smoothing=50, n_is_samples=500)
    >>> ll = s.fit(ids, time, dv, AMT=amt).loglik_is_
    """

    def __init__(self, model="one_compartment", *, method="focei", theta=None, omega=None, sigma=None, eta=None,
                 eta_model="exponential", error="proportional", covariates=None, max_iter=200, tol=1e-6,
                 max_inner_iter=50, covariance=True, covariance_matrix="sandwich", device=None, n_burn=5,
                 n_exploratory=300, n_smoothing=100, exploratory_alpha=0.0, smoothing_alpha=1.0,
                 simulated_annealing=True, n_annealing=None, annealing_factor=0.97, n_chains=1, n_kernel_iter=(2, 2, 2),
                 target_acceptance=0.4, rw_step=0.4, rw_init=0.5, optimization_iter=20, optimization_tol=1e-4,
                 n_fim_iter=200, n_is_samples=5000, is_df=4, seed=23456):
        # Stored by the native owner; validated at fit.
        return _NLME(self, _OP_INITIALIZE, (model, method, theta, omega, sigma, eta, eta_model, error, covariates,
                                            max_iter, tol, max_inner_iter, covariance, covariance_matrix, device,
                                            n_burn, n_exploratory, n_smoothing, exploratory_alpha, smoothing_alpha,
                                            simulated_annealing, n_annealing, annealing_factor, n_chains,
                                            n_kernel_iter, target_acceptance, rw_step, rw_init, optimization_iter,
                                            optimization_tol, n_fim_iter, n_is_samples, is_df, seed), _CONTEXT)

    def fit(self, ID, TIME, DV, *, AMT=None, EVID=None, MDV=None, RATE=None, CMT=None, SS=None, II=None,
            ADDL=None, COV=None):
        """Estimate the model from NONMEM-style records.

        Records are grouped by ``ID`` and ordered by ``TIME`` (records with
        equal times keep their order). ``EVID`` 0 is an observation (unless
        ``MDV`` is 1), 1 a dose, 2 another event, 3 a reset, 4 a reset and
        dose; without ``EVID``, a record with ``AMT > 0`` is a dose. ``RATE``
        > 0 makes a dose an infusion of duration ``AMT / RATE``. ``SS`` 1 (or
        2, without reset) gives the steady state of doses every ``II`` (an
        infusion may last longer than ``II``); ``ADDL`` adds that many further
        doses every ``II``. The records follow the same rules as
        :func:`mojolearn.pharmacometrics.simulate`: a prediction is the
        concentration at the record's time before the record's own dose, and
        an additional dose that falls exactly at an observation's time is
        given after that observation (the observation is a trough). To have
        a dose at an observation's time counted in that observation, give it
        as its own dose record placed before the observation record: records
        at equal times are taken in their order. At most 32 infusions may run
        at once and at most 32 records with ``ADDL`` may have doses still to
        come in one subject; data that need more are refused when the records
        are read.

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
