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
# lane nmtran-1: NM-TRAN control streams, parsed in Mojo (nlme/nmtran.mojo, bindings/nlme_nmtran_door.mojo)
_OP_READ_NMTRAN, _OP_FROM_NMTRAN, _OP_TO_NMTRAN = 4, 5, 6


#: lane nlme-light-1 (2026-11-29): the family's unit bindings (nlme/unit_abi.mojo). The door runs them by one native
#: call each; their module init publishes the unit's native entry, so they are loaded here, at import, never during a
#: call. The GPU units serve the GPU door; the host units serve the host door and the GPU door's device='cpu' route
#: (`_mojolearn_nlme_host` publishes the base host unit beside its own door).
#: Lane laplace-scratch-2 (2026-12-01): Laplace runs the directional passes inside these units at every width
#: (nlme/laplace_hd.mojo); the two jet Laplace units (`_mojolearn_nlme_three_laplace`, `_mojolearn_nlme_ext_laplace`
#: and their `_host` twins) were deleted 2026-12-01 with the jets
#: (docs/TOMBSTONES.md MOJOLEARN_NLME_JETS).
_GPU_UNITS = ("_mojolearn_nlme_ext",)
_HOST_UNITS = ("_mojolearn_nlme_host", "_mojolearn_nlme_ext_host")


def _load_units(_backend):
    # glue: import-time loads of the fixed unit binding names, never user data or product execution. A unit that is
    # not built leaves the package importable: a call that needs it raises the native table's "provider is not
    # published" with the unit's table name.
    if _backend._CPU_ONLY is None:
        for name in _GPU_UNITS:  # glue: fixed module-import binding names
            try:
                _backend.binding(name, "identical")
            except (ImportError, AttributeError, ValueError, RuntimeError, TypeError, OSError):
                pass
    for basename in _HOST_UNITS:  # glue: fixed module-import binding names
        try:
            _backend.load_host_module(basename)  # import-time: the host units' module init publishes their entries
        except (ImportError, AttributeError, ValueError, RuntimeError, TypeError, OSError):
            pass


def _connect():
    # glue: import-time connection of the compiled owner, once; an install
    # without the binding keeps the package importable and the first call
    # raises the reason
    from types import BuiltinFunctionType
    from . import _backend
    _load_units(_backend)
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

# `digest_` / `training_digest_` (lane cov-audit-all, 2026-12-01): the shared property objects and this family's rows
# of the digest tables (the constructor settings `predict` reads), read only when asked
from ._mode import DigestMixin as _DigestMixin
from . import _digest_rows_pmx  # noqa: F401 - the pharmacometrics model's digest rows, before the class


class NonlinearMixedEffects(_DigestMixin):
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
        Bioavailability is 1 and there is no lag time unless
        ``dose_parameters`` estimates them. At most 30 parameters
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
    error : {'proportional', 'additive', 'combined', 'combined2', 'combined1'}, default='proportional'
        Residual error model. ``'combined'`` (or ``'combined2'``): the
        variances add, variance sigma_add + sigma_prop f^2 (NONMEM's
        ``Y = F + F*EPS(1) + EPS(2)``; nlmixr2's ``add + prop`` with its
        default ``addProp='combined2'``). ``'combined1'``: the standard
        deviations add, sd = a + b f with ``sigma = [a**2, b**2]`` (nlmixr2's
        ``'combined1'``; NONMEM's ``W = THETA(a) + THETA(b)*F``,
        ``Y = F + W*EPS(1)``, ``$SIGMA 1 FIX``).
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
        ``nbExploratoryIterations``, whose default is 500]. They follow the
        ``n_burn`` iterations; saemix counts its burn-in among the K1
        iterations, so its defaults run 300 + 100 iterations in all where
        these run 5 + 300 + 100.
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
        ``n_exploratory`` [saemix ``nbiter.sa``, which counts from the first
        iteration, burn-in included].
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
    theta_bounds : sequence of (lower, upper) or None, default=None
        Bounds of each THETA, in ``theta``'s order, as NONMEM's ``$THETA
        (lower, initial, upper)``: each entry None (no bound) or a pair whose
        sides are numbers or None. A typical value's lower bound is at least 0
        (0 is its natural bound); the initial value must lie strictly inside.
        The optimiser moves a bounded THETA on an unconstrained scale:
        ``lower + exp(x)``, ``upper - exp(x)``, or the scaled logistic
        ``lower + (upper - lower) / (1 + exp(-x))`` for both bounds (the
        transform nlmixr2 uses for a bounded THETA), so an estimate stays inside
        its bounds. Not available with ``method='saem'``.
    theta_fixed : sequence of bool or None, default=None
        Which THETAs are fixed (NONMEM's ``FIX``): a fixed THETA keeps its
        initial value, is not estimated and has no standard error (NaN); it
        is left out of the covariance step, of the eigenvalues and of the
        parameter count of AIC and BIC.
    covariate_bounds : sequence of (lower, upper) or None, default=None
        Bounds of each covariate effect's THETA, in ``covariates``' order, as
        ``theta_bounds``.
    covariate_fixed : sequence of bool or None, default=None
        Which covariate effects' THETAs are fixed, as ``theta_fixed`` (for
        example an allometric exponent fixed at 0.75:
        ``covariates=[("CL", 0, "power", 70.0, 0.75)]``,
        ``covariate_fixed=[True]``).
    omega_fixed : bool, sequence of bool or None, default=None
        True fixes the whole OMEGA (a full block is fixed whole, as
        ``$OMEGA BLOCK(n) FIX``); for a diagonal OMEGA, one bool per random
        effect fixes single variances.
    sigma_fixed : bool, sequence of bool or None, default=None
        True fixes every residual variance; or one bool per variance (two for
        a combined error: additive, proportional).
    parameterization : {'clearance', 'rate', 'rate_clearance'}, default='clearance'
        The structural parameters ``theta`` (and ``eta``, ``covariates``)
        name: ``'clearance'`` the clearances and volumes above (NONMEM's
        TRANS2 / TRANS4); ``'rate'`` the elimination rate constant K, the
        central volume and the transfer rate constants (NONMEM's TRANS1):
        (K, V), (KA, K, V), (K, V1, K12, K21), (KA, K, V1, K12, K21),
        (K, V1, K12, K21, K13, K31) and (KA, K, V1, K12, K21, K13, K31), the
        central compartment numbered 1 also for the oral models (NONMEM's
        ADVAN4 K23, K32 are K12, K21 here); ``'rate_clearance'`` K and CL with
        V = CL / K, for the one-compartment models only: (K, CL) and
        (KA, K, CL), the form of nlme's ``SSfol``. The same closed forms; only
        which quantities carry THETAs and random effects changes.
    dose_parameters : sequence of {'ALAG1', 'F1'} or None, default=None
        Estimate the lag time (``'ALAG1'``) and the bioavailability
        (``'F1'``) of doses into compartment 1 (an oral model's depot, an IV
        model's central compartment), as NONMEM's ``ALAG1`` and ``F1``. Each
        named one becomes a structural parameter after the model's own
        (ALAG1 first): give its initial value in ``theta``; ``eta``,
        ``covariates``, ``theta_bounds`` (for example ``(0, 1)`` on F1) and
        ``theta_fixed`` name it as any other. Every dose into compartment 1
        must then be a bolus without steady state (an infusion's duration or a
        steady state would depend on them as well); such records are refused.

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
        ETA shrinkage by standard deviation, 1 - sd(EBE) / sqrt(OMEGA) per
        random effect (NONMEM's ETASHRINKSD, as a fraction).
    eps_shrinkage_ : float
        EPS shrinkage by standard deviation, 1 - sd(IWRES) (EPSSHRINKSD).
    eta_shrinkage_vr_ : Array of float64
        ETA shrinkage by variance, 1 - var(EBE) / OMEGA (ETASHRINKVR).
    ebv_shrinkage_, ebv_shrinkage_vr_ : Array of float64
        EBV shrinkage (EBVSHRINKSD, EBVSHRINKVR): from each subject's
        conditional variance V of its random effects at its EBE (the inverse
        of the first-order approximation of half the Hessian of its
        objective; with SAEM, at the conditional modes), EBVSHRINKVR =
        mean(V) / OMEGA and EBVSHRINKSD = 1 - sqrt(1 - EBVSHRINKVR).
    eps_shrinkage_vr_ : float
        EPS shrinkage by variance, 1 - var(IWRES) (EPSSHRINKVR).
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

    # py-out-owed: bindings/nlme_native_door.mojo:559 PACK reorders per-record outputs in door loops (_scatter, _rows32)
    def __init__(self, model="one_compartment", *, method="focei", theta=None, omega=None, sigma=None, eta=None,
                 eta_model="exponential", error="proportional", covariates=None, max_iter=200, tol=1e-6,
                 max_inner_iter=50, covariance=True, covariance_matrix="sandwich", device=None, n_burn=5,
                 n_exploratory=300, n_smoothing=100, exploratory_alpha=0.0, smoothing_alpha=1.0,
                 simulated_annealing=True, n_annealing=None, annealing_factor=0.97, n_chains=1, n_kernel_iter=(2, 2, 2),
                 target_acceptance=0.4, rw_step=0.4, rw_init=0.5, optimization_iter=20, optimization_tol=1e-4,
                 n_fim_iter=200, n_is_samples=5000, is_df=4, seed=23456, theta_bounds=None, theta_fixed=None,
                 covariate_bounds=None, covariate_fixed=None, omega_fixed=None, sigma_fixed=None,
                 parameterization="clearance", dose_parameters=None):
        # Stored by the native owner; validated at fit.
        return _NLME(self, _OP_INITIALIZE, (model, method, theta, omega, sigma, eta, eta_model, error, covariates,
                                            max_iter, tol, max_inner_iter, covariance, covariance_matrix, device,
                                            n_burn, n_exploratory, n_smoothing, exploratory_alpha, smoothing_alpha,
                                            simulated_annealing, n_annealing, annealing_factor, n_chains,
                                            n_kernel_iter, target_acceptance, rw_step, rw_init, optimization_iter,
                                            optimization_tol, n_fim_iter, n_is_samples, is_df, seed, theta_bounds,
                                            theta_fixed, covariate_bounds, covariate_fixed, omega_fixed,
                                            sigma_fixed, parameterization, dose_parameters), _CONTEXT)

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

    @classmethod
    def from_nmtran(cls, control_stream, **params):
        """Build the estimator from a NONMEM control stream.

        The control stream is read as :func:`read_nmtran` reads it, and the
        estimator takes the model, the estimation method and every initial
        estimate it sets. ``params`` sets any other constructor parameter
        (for example ``device`` or ``max_iter``); the parameters the control
        stream defines (``model``, ``theta``, ``omega``, ``sigma``, ``eta``,
        ``eta_model``, ``error``, ``covariates``, and the bounds and FIX of
        ``$THETA``, ``$OMEGA`` and ``$SIGMA``: ``theta_bounds``,
        ``theta_fixed``, ``covariate_bounds``, ``covariate_fixed``,
        ``omega_fixed``, ``sigma_fixed``; and ``parameterization`` for TRANS1
        rate constants, ``dose_parameters`` for ``ALAG1`` / ``F1`` defined in
        ``$PK``) cannot be given. ``W = THETA(a) + THETA(b)*F`` with
        ``$SIGMA 1 FIX`` is ``error='combined1'``. A covariate factor
        with a numeric exponent (``(WT/70)**0.75``, or ``THETA(1)*WGT``) is a
        power effect with that exponent fixed.

        The data are passed to :meth:`fit` as arrays: ``read_nmtran(...)
        ["columns"]`` gives the position of each data item in the data file,
        and ``["cov_columns"]`` the columns of ``COV`` in order (an IF switch's
        covariate is its indicator, 1 where the condition holds and 0
        elsewhere). After a fit, the estimates are also given in NONMEM's
        order and scale: ``nm_theta_``, ``nm_omega_``, ``nm_sigma_``, their
        standard errors ``nm_theta_se_``, ``nm_omega_se_``, ``nm_sigma_se_``,
        their names ``nm_parameter_names_`` (THETA(1), ..., OMEGA(1,1), ...,
        SIGMA(1,1), ...), and ``nm_bounds_message_``, which names every THETA
        outside the bounds of its ``$THETA`` record (the estimator holds the
        bounds of typical values and covariate THETAs; the IF branch of an
        IF / ELSE switch is a ratio of two THETAs and is only checked).

        Parameters
        ----------
        control_stream : str
            The control stream's text, or the path of its file.
        **params
            Further constructor parameters.

        Returns
        -------
        NonlinearMixedEffects

        Examples
        --------
        >>> from mojolearn.pharmacometrics import NonlinearMixedEffects
        >>> text = '''$PROBLEM one compartment
        ... $INPUT ID TIME AMT DV
        ... $DATA data.csv IGNORE=@
        ... $SUBROUTINES ADVAN1 TRANS2
        ... $PK
        ...   CL = THETA(1)*EXP(ETA(1))
        ...   V = THETA(2)*EXP(ETA(2))
        ...   S1 = V
        ... $ERROR
        ...   Y = F*(1+EPS(1))
        ... $THETA (0, 2) (0, 20)
        ... $OMEGA 0.09 0.04
        ... $SIGMA 0.01
        ... $ESTIMATION METHOD=1 INTERACTION
        ... '''
        >>> m = NonlinearMixedEffects.from_nmtran(text)
        >>> m.method, list(m.theta)
        ('focei', [2.0, 20.0])
        """
        return _NLME(cls.__new__(cls), _OP_FROM_NMTRAN, (control_stream, params, cls.__init__.__kwdefaults__), _CONTEXT)

    def to_nmtran(self):
        """The control stream with the final estimates.

        Returns the control stream this estimator was built from
        (:meth:`from_nmtran`) with its ``$THETA``, ``$OMEGA`` and ``$SIGMA``
        records holding the fitted values, in NONMEM's order and scale, with
        their bounds, ``FIX`` and block shapes as written; every other line
        is unchanged.

        Returns
        -------
        str
        """
        return _NLME(self, _OP_TO_NMTRAN, (), _CONTEXT)


def read_nmtran(control_stream):
    """Read a NONMEM control stream (NM-TRAN) into the estimator's model specification.

    The control stream is parsed in full; what it says that the estimator
    cannot do is refused with the record, its line and its text, never
    approximated. Records: ``$PROBLEM``, ``$INPUT``, ``$DATA``,
    ``$SUBROUTINES`` (ADVAN1, 2, 3, 4, 11, 12 with TRANS2 / TRANS4, or
    TRANS1 written as ratios such as ``K = CL/V``), ``$PK``, ``$ERROR``,
    ``$THETA``, ``$OMEGA``, ``$SIGMA``, ``$ESTIMATION``, ``$COVARIANCE``,
    ``$TABLE``, ``$ABBREVIATED REPLACE`` and ``$SIZES``.

    ``$PK`` takes typical values ``TVCL = THETA(1)`` with covariate factors
    ``(WT/70)**THETA(4)``, ``EXP(THETA(5)*(AGE-40))``,
    ``(1+THETA(6)*(CRCL-100))`` or ``THETA(7)**SEX``; random effects
    ``CL = TVCL*EXP(ETA(1))``, ``TVCL+ETA(1)`` or ``TVCL*(1+ETA(1))``
    (or ``MU_1 = LOG(TVCL)`` with ``CL = EXP(MU_1+ETA(1))``); switches
    ``IF (SEX.EQ.1) TVCL = TVCL*THETA(5)`` or ``*(1+THETA(5))``, and
    ``IF (SEX.EQ.1) THEN TVCL = THETA(1) ELSE TVCL = THETA(5) ENDIF``;
    ``S1 = V`` (the central volume), ``F1 = 1`` and ``ALAG1 = 0``.
    ``$ERROR`` takes ``Y = F + EPS(1)`` (additive), ``F*(1+EPS(1))``,
    ``F + F*EPS(1)`` or ``F*EXP(EPS(1))`` (proportional),
    ``F + F*EPS(1) + EPS(2)`` (combined), and ``Y = F + W*EPS(1)`` with
    ``W = THETA(n)``, ``THETA(n)*F`` or
    ``SQRT(THETA(n)**2 + THETA(m)**2*F**2)`` and ``$SIGMA 1 FIX``;
    ``IPRED = F``, ``IRES = DV - IPRED`` and ``IWRES = IRES/W``.
    ``$ESTIMATION METHOD=0`` is ``'fo'``, ``METHOD=1`` ``'foce'``, with
    ``INTERACTION`` ``'focei'``, with ``LAPLACIAN INTERACTION``
    ``'laplace'``, ``METHOD=SAEM`` ``'saem'`` (``NBURN``, ``NITER``,
    ``ISAMPLE``, ``SEED``); ``MAXEVAL`` caps the outer iterations and
    ``SIGDIGITS=n`` sets ``tol = 10**-n``. Without ``$COVARIANCE`` the
    covariance step is off; ``MATRIX=R`` or ``S`` picks its form.

    Refused by name: ``$PRED``, ``$DES`` / ``$MODEL`` and the ODE ADVANs,
    TRANS3, TRANS5, TRANS6, any ``FIX`` parameter (other than ``0 FIX`` on
    an OMEGA diagonal, which removes that random effect, and the ``$SIGMA``
    of a W form), a covariate factor with a fixed exponent, a lag time,
    bioavailability other than 1, a scale other than the central volume,
    an OMEGA block over only some of the random effects, ``BLOCK SAME`` and
    the log-transformed-both-sides error.

    The data file is not read: the specification names it and its
    ``IGNORE`` / ``ACCEPT`` rules, and the caller passes the columns to
    :meth:`NonlinearMixedEffects.fit`.

    Parameters
    ----------
    control_stream : str
        The control stream's text (anything holding a newline or a ``$``),
        or the path of its file.

    Returns
    -------
    dict
        ``'estimator'`` (the :class:`NonlinearMixedEffects` constructor
        values), ``'problem'``, ``'advan'``, ``'trans'``, ``'model'``,
        ``'parameters'`` and ``'nonmem_parameters'`` (the model's parameter
        names, the estimator's and the control stream's), ``'input'``
        (name, synonym, dropped per column), ``'columns'`` (each data item's
        position in the data file), ``'cov_columns'`` (label, source column
        and indicator condition of each ``COV`` column), ``'data'`` (file,
        resolved path, ignore character, ignore and accept conditions),
        ``'theta_init'``, ``'theta_lower'``, ``'theta_upper'``,
        ``'theta_fix'``, ``'theta_roles'`` (each THETA's name, role and
        label), ``'eta_index'`` (each ETA's index in the estimator's
        ``eta``, None for an ETA held at 0), ``'tables'`` (each ``$TABLE``'s
        file and items with the output each shows) and ``'notes'`` (what was
        read with a note: options with no effect here, ``$TABLE`` items the
        estimator does not produce, bounds it does not hold).

    Raises
    ------
    ValueError
        For anything outside the forms above, naming the line.

    Examples
    --------
    >>> from mojolearn.pharmacometrics import read_nmtran
    >>> spec = read_nmtran('''$PROBLEM oral
    ... $INPUT ID TIME AMT DV WT
    ... $DATA theo.csv
    ... $SUBROUTINES ADVAN2 TRANS2
    ... $PK
    ...   TVCL = THETA(2)*(WT/70)**THETA(4)
    ...   KA = THETA(1)*EXP(ETA(1))
    ...   CL = TVCL*EXP(ETA(2))
    ...   V = THETA(3)*EXP(ETA(3))
    ...   S2 = V
    ... $ERROR
    ...   Y = F + F*EPS(1) + EPS(2)
    ... $THETA (0, 1.5) (0, 0.04) (0, 0.5) 0.75
    ... $OMEGA 0.5 0.1 0.1
    ... $SIGMA 0.01 0.1
    ... $ESTIMATION METHOD=1 INTER
    ... ''')
    >>> spec["estimator"]["covariates"]
    [('CL', 0, 'power', 70.0, 0.75)]
    """
    return _NLME(None, _OP_READ_NMTRAN, (control_stream,), _CONTEXT)
