classdef NonlinearMixedEffects < mojolearn.Model
%NONLINEARMIXEDEFFECTS  Population nonlinear mixed-effects model fitted by maximum likelihood (NONMEM-style estimation).
%
%   m = mojolearn.NonlinearMixedEffects(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table of numeric and logical variables (a cell of numbers is read as its numbers; a text or categorical variable is refused).
%
%   Parameters (name-value; [] is Python's None):
%     model: The structural model: 'one_compartment', 'one_compartment_oral', 'two_compartment', 'two_compartment_oral', 'three_compartment' or 'three_compartment_oral' (str, default "one_compartment").
%     method: 'focei', 'foce', 'fo', 'laplace' or 'saem' (str, default "focei").
%     theta: Initial typical values of the model's parameters, in order; each positive. Required (list|array|float|None, default null).
%     omega: Initial OMEGA: one variance per random effect, or a full q x q block (an array). Required (list|array|None, default null).
%     sigma: Initial residual variances (two for a combined error). Required (list|array|None, default null).
%     eta: The parameters that carry a random effect, in OMEGA's order: their names joined by the unit separator (U+001F); None gives every parameter one (str|None, default null).
%     eta_model: 'exponential', 'additive' or 'proportional' for every random effect, or one name per random effect joined by the unit separator (U+001F) (str, default "exponential").
%     error: 'proportional', 'additive', 'combined' (or 'combined2'), 'combined1' or 'log_additive' (additive on the logarithm of the prediction: DV, the predictions and the simulated values are logarithms) (str, default "proportional").
%     covariates: Covariate effects, each 'parameter, column, kind, reference, initial' with the fields joined by the unit separator (U+001F) and the effects by the record separator (U+001E); at most eight (str|None, default null).
%     max_iter: Maximum outer iterations; 0 evaluates the objective at the initial values and estimates nothing (int, default 200).
%     tol: Relative change of the OFV at which estimation stops (float, default 1e-06).
%     max_inner_iter: Maximum Newton steps of each subject's random-effect search (int, default 50).
%     covariance: Run the covariance step (bool, default true).
%     covariance_matrix: 'sandwich' (or 'r,s'), 'R' or 'S' (str, default "sandwich").
%     device: Where fit, predict and simulate run: None uses this library's device; 'gpu' or 'cpu' must name the device this library was built for (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%     n_burn: SAEM: burn-in iterations (int, default 5).
%     n_exploratory: SAEM: exploratory iterations (int, default 300).
%     n_smoothing: SAEM: smoothing iterations (int, default 100).
%     exploratory_alpha: SAEM: step size exponent of the exploratory iterations (float, default 0.0).
%     smoothing_alpha: SAEM: step size exponent of the smoothing iterations (float, default 1.0).
%     simulated_annealing: SAEM: keep the variances large in the first iterations (bool, default true).
%     n_annealing: SAEM: iterations with simulated annealing; None is half of n_exploratory (int|None, default null).
%     annealing_factor: SAEM: the annealing decay factor (float, default 0.97).
%     n_chains: SAEM: MCMC chains per subject (int, default 1).
%     n_kernel_iter: SAEM: draws from the prior, component and block random-walk passes per iteration (tuple, default [2, 2, 2]).
%     target_acceptance: SAEM: acceptance rate the random-walk scales adapt to (float, default 0.4).
%     rw_step: SAEM: adaptation rate of the random-walk scales (float, default 0.4).
%     rw_init: SAEM: initial random-walk scale (float, default 0.5).
%     optimization_iter: SAEM: iterations of the numerical M-step (int, default 20).
%     optimization_tol: SAEM: tolerance of the numerical M-step (float, default 0.0001).
%     n_fim_iter: SAEM: simulation steps for the Fisher information (int, default 200).
%     n_is_samples: SAEM: importance samples per subject (int, default 5000).
%     is_df: SAEM: degrees of freedom of the importance-sampling proposal (int, default 4).
%     seed: SAEM: seed of every random draw of the fit. Also takes a `RandomStream`: each fit draws its next seed from the stream, so repeated fits differ in a reproducible sequence, and inside a search, a cross-validation function or a meta-estimator every fit draws its own seed (an integer gives every fit the same seed). IterativeImputer, the conformal classes and the causal estimators give every fit of their estimator within one of their calls the same seed, as the per-step and per-fold copies of the libraries they follow each start from a copy of the generator; a Bagging sets its members' seeds from its own (int|estimator, default 23456).
%     theta_bounds: Bounds of each THETA: an n x 2 array (lower, upper), NaN for no bound (array|None, default null).
%     theta_fixed: Which THETAs are fixed (one 0 / 1 per THETA) (list|None, default null).
%     covariate_bounds: Bounds of each covariate effect's THETA, as theta_bounds (array|None, default null).
%     covariate_fixed: Which covariate effects' THETAs are fixed (list|None, default null).
%     omega_fixed: True fixes the whole OMEGA; or one 0 / 1 per random effect of a diagonal OMEGA (bool|list|None, default null).
%     sigma_fixed: True fixes every residual variance; or one 0 / 1 per variance (bool|list|None, default null).
%     parameterization: 'clearance', 'rate' or 'rate_clearance' (str, default "clearance").
%     dose_parameters: Any of 'ALAG1', 'F1', 'R1' and 'D1' (joined by the unit separator U+001F): the lag time and the bioavailability of doses into compartment 1, and the rate and the duration of its infusions whose RATE is -1 (rate R1, duration F1 AMT / R1) or -2 (duration D1, rate F1 AMT / D1), each estimated as a structural parameter after the model's own, in that order (str|None, default null).
%   Methods: simulate, to_nmtran
%   Fitted attributes (properties): theta_, theta_se_, covariate_theta_, covariate_theta_se_, omega_, phi_, omega_se_, sigma_, sigma_se_, covariance_, correlation_, ofv_hessian_inverse_, ofv_data_gradient_, ofv_mixed_derivative_, ofv_newton_decrement_, spec_codes_, covariance_eigenvalues_, gradient_, eta_shrinkage_, eta_shrinkage_vr_, ebv_shrinkage_, ebv_shrinkage_vr_, eta_, subject_ids_, pred_, ipred_, iwres_, cwres_, covariance_lin_, se_lin_, cond_mean_eta_, cond_var_eta_, history_, covariance_message_, covariance_ok_, condition_number_, ofv_, loglik_, aic_, bic_, n_iter_, n_evaluations_, converged_, n_subjects_, n_observations_, eps_shrinkage_, eps_shrinkage_vr_, loglik_is_, loglik_lin_, ofv_lin_, covariance_lin_ok_, nm_theta_, nm_theta_se_, nm_omega_, nm_omega_se_, nm_sigma_, nm_sigma_se_, nm_parameter_names_, nm_bounds_message_, nmtran_spec_
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        theta_  % Final THETA estimates.
        theta_se_  % Standard errors of THETA (NaN when the covariance step fails or is off).
        covariate_theta_  % Final covariate-effect THETAs.
        covariate_theta_se_  % Their standard errors.
        omega_  % Final OMEGA.
        phi_  % The fitted outer parameters of the estimation (Python's _nlme_phi).
        omega_se_  % Standard errors of OMEGA (NaN off its parameters).
        sigma_  % Final SIGMA (variances).
        sigma_se_  % Standard errors of SIGMA.
        covariance_  % Covariance of the estimates (THETA, covariate THETAs, OMEGA's parameters, SIGMA).
        correlation_  % Correlation matrix of the estimates.
        ofv_hessian_inverse_  % The inverse of the Hessian of the objective function value with respect to the estimates, in covariance_'s order (THETA, covariate THETAs, OMEGA's parameters, SIGMA), whatever covariance_matrix was asked: the covariance step computes the R matrix for 'sandwich' and for 'R' alike, and with 'R' this is covariance_ / 2. A fixed parameter's row and column are NaN. Available after a fit with covariance=True and covariance_matrix 'sandwich' or 'R' whose step succeeded.
        ofv_data_gradient_  % The gradient of the objective function value with respect to each record's observation (DV) at the final estimates, one value per record in input order; 0 for a record that is not an observation. It is taken through the method's own approximation (FO, FOCE, FOCEI or Laplace), with each subject's random effects following the observations. Available after a fit with covariance=True and covariance_matrix 'sandwich' or 'R' whose step succeeded, with method 'fo', 'foce', 'focei' or 'laplace', on the estimator that was fitted.
        ofv_mixed_derivative_  % The mixed second derivative of the objective function value with respect to each estimate (rows, in covariance_'s order: THETA, covariate THETAs, OMEGA's parameters, SIGMA) and each record's observation (columns, in input order), shape (n_estimates, n_records). The row of a fixed parameter is NaN and the column of a record that is not an observation is 0. With ofv_hessian_inverse_ it gives how the estimates move with the observations: minus ofv_hessian_inverse_ times this matrix, a fixed parameter's entries read as 0. For method 'fo' it is computed in closed form. For 'foce', 'focei' and 'laplace' it is a central difference of the exact gradient ofv_data_gradient_ along each estimate, with the step h of the covariance step's own Hessian: one hundredth of the larger of 1 and the size of the fit's internal parameter (the logarithm of a THETA, of an OMEGA standard deviation or of a residual standard deviation). Its error is of the order of h squared, a few parts in 100,000 of the gradient's third derivative along the step, plus the gradient's float32 rounding divided by 2 h. Available when ofv_data_gradient_ is.
        ofv_newton_decrement_  % Two numbers. The first is the gradient of the objective function value at the final estimates measured by the inverse of its Hessian (gradient' Hessian^-1 gradient over the free parameters), which is twice the decrease of the objective a Newton step would still gain. It is 0 at a stationary point. The second is the most the first can be for a fit that ended by its stopping rule, 20 tol (1 + |ofv_|) (with 1e-7 for a smaller tol): a first number above it says the search stopped before a stationary point, for example at max_iter. Available when ofv_data_gradient_ is.
        spec_codes_  % Nine whole numbers that describe the fit for a gradient through it: 0 when ofv_data_gradient_ and ofv_mixed_derivative_ are available, else a sum of 1 for a SAEM fit, 2 for a fit whose covariance step computed no R matrix and 4 for a model loaded from a file; the number of records (0 for a SAEM fit and a loaded model, which keep none); the number of estimates; the numbers of THETAs, of covariate THETAs, of random effects, of OMEGA parameters and of SIGMA parameters; and the method's code (0 FO, 1 FOCE, 2 FOCEI, 3 Laplace, 4 SAEM).
        covariance_eigenvalues_  % Eigenvalues of correlation_, ascending.
        gradient_  % Gradient of the OFV at the estimates.
        eta_shrinkage_  % ETA shrinkage by standard deviation (ETASHRINKSD).
        eta_shrinkage_vr_  % ETA shrinkage by variance (ETASHRINKVR).
        ebv_shrinkage_  % EBV shrinkage (EBVSHRINKSD).
        ebv_shrinkage_vr_  % EBV shrinkage by variance (EBVSHRINKVR).
        eta_  % Empirical Bayes estimates, one row per subject in ascending ID order.
        subject_ids_  % The subjects' IDs, ascending.
        pred_  % Population predictions, one per record in input order. A dose record's prediction includes its own bolus dose, as in NONMEM.
        ipred_  % Individual predictions.
        iwres_  % Individual weighted residuals (NaN on non-observation records).
        cwres_  % Conditional weighted residuals (NaN on non-observation records).
        covariance_lin_  % SAEM only: the covariance by linearisation.
        se_lin_  % SAEM only: the standard errors by linearisation.
        cond_mean_eta_  % SAEM only: the conditional mean of each subject's random effects.
        cond_var_eta_  % SAEM only: their conditional variance.
        history_  % SAEM only: the estimates after each iteration.
        covariance_message_  % Why the covariance step failed (NONMEM's words), or ''.
        covariance_ok_  % Whether the covariance step succeeded.
        condition_number_  % Largest over smallest eigenvalue of correlation_.
        ofv_  % Objective function value at the estimates.
        loglik_  % Log-likelihood with its constant.
        aic_  % AIC.
        bic_  % BIC.
        n_iter_  % Outer iterations run.
        n_evaluations_  % Objective evaluations.
        converged_  % Whether estimation converged.
        n_subjects_  % Subjects in the fit.
        n_observations_  % Observation records in the fit.
        eps_shrinkage_  % EPS shrinkage by standard deviation (EPSSHRINKSD).
        eps_shrinkage_vr_  % EPS shrinkage by variance (EPSSHRINKVR).
        loglik_is_  % SAEM only: the log-likelihood by importance sampling.
        loglik_lin_  % SAEM only: the log-likelihood by linearisation.
        ofv_lin_  % SAEM only: the FOCEI objective at the SAEM estimates.
        covariance_lin_ok_  % SAEM only: whether the linearised covariance succeeded.
        nm_theta_  % THETA in NONMEM's order (from_nmtran only).
        nm_theta_se_  % Their standard errors (from_nmtran only).
        nm_omega_  % OMEGA in NONMEM's order (from_nmtran only).
        nm_omega_se_  % Its standard errors (from_nmtran only).
        nm_sigma_  % SIGMA in NONMEM's order (from_nmtran only).
        nm_sigma_se_  % Its standard errors (from_nmtran only).
        nm_parameter_names_  % THETA(1), ..., OMEGA(1,1), ..., SIGMA(1,1), ... (from_nmtran only).
        nm_bounds_message_  % Every THETA outside its $THETA bounds (from_nmtran only).
        nmtran_spec_  % The control stream's specification (from_nmtran only).
    end

    methods
        function obj = NonlinearMixedEffects(varargin)
            obj@mojolearn.Model('NonlinearMixedEffects', varargin{:});
        end

        function v = get.theta_(obj), v = obj.attribute('theta_'); end
        function v = get.theta_se_(obj), v = obj.attribute('theta_se_'); end
        function v = get.covariate_theta_(obj), v = obj.attribute('covariate_theta_'); end
        function v = get.covariate_theta_se_(obj), v = obj.attribute('covariate_theta_se_'); end
        function v = get.omega_(obj), v = obj.attribute('omega_'); end
        function v = get.phi_(obj), v = obj.attribute('phi_'); end
        function v = get.omega_se_(obj), v = obj.attribute('omega_se_'); end
        function v = get.sigma_(obj), v = obj.attribute('sigma_'); end
        function v = get.sigma_se_(obj), v = obj.attribute('sigma_se_'); end
        function v = get.covariance_(obj), v = obj.attribute('covariance_'); end
        function v = get.correlation_(obj), v = obj.attribute('correlation_'); end
        function v = get.ofv_hessian_inverse_(obj), v = obj.attribute('ofv_hessian_inverse_'); end
        function v = get.ofv_data_gradient_(obj), v = obj.attribute('ofv_data_gradient_'); end
        function v = get.ofv_mixed_derivative_(obj), v = obj.attribute('ofv_mixed_derivative_'); end
        function v = get.ofv_newton_decrement_(obj), v = obj.attribute('ofv_newton_decrement_'); end
        function v = get.spec_codes_(obj), v = obj.attribute('spec_codes_'); end
        function v = get.covariance_eigenvalues_(obj), v = obj.attribute('covariance_eigenvalues_'); end
        function v = get.gradient_(obj), v = obj.attribute('gradient_'); end
        function v = get.eta_shrinkage_(obj), v = obj.attribute('eta_shrinkage_'); end
        function v = get.eta_shrinkage_vr_(obj), v = obj.attribute('eta_shrinkage_vr_'); end
        function v = get.ebv_shrinkage_(obj), v = obj.attribute('ebv_shrinkage_'); end
        function v = get.ebv_shrinkage_vr_(obj), v = obj.attribute('ebv_shrinkage_vr_'); end
        function v = get.eta_(obj), v = obj.attribute('eta_'); end
        function v = get.subject_ids_(obj), v = obj.attribute('subject_ids_'); end
        function v = get.pred_(obj), v = obj.attribute('pred_'); end
        function v = get.ipred_(obj), v = obj.attribute('ipred_'); end
        function v = get.iwres_(obj), v = obj.attribute('iwres_'); end
        function v = get.cwres_(obj), v = obj.attribute('cwres_'); end
        function v = get.covariance_lin_(obj), v = obj.attribute('covariance_lin_'); end
        function v = get.se_lin_(obj), v = obj.attribute('se_lin_'); end
        function v = get.cond_mean_eta_(obj), v = obj.attribute('cond_mean_eta_'); end
        function v = get.cond_var_eta_(obj), v = obj.attribute('cond_var_eta_'); end
        function v = get.history_(obj), v = obj.attribute('history_'); end
        function v = get.covariance_message_(obj), v = obj.attribute('covariance_message_'); end
        function v = get.covariance_ok_(obj), v = obj.attribute('covariance_ok_'); end
        function v = get.condition_number_(obj), v = obj.attribute('condition_number_'); end
        function v = get.ofv_(obj), v = obj.attribute('ofv_'); end
        function v = get.loglik_(obj), v = obj.attribute('loglik_'); end
        function v = get.aic_(obj), v = obj.attribute('aic_'); end
        function v = get.bic_(obj), v = obj.attribute('bic_'); end
        function v = get.n_iter_(obj), v = obj.attribute('n_iter_'); end
        function v = get.n_evaluations_(obj), v = obj.attribute('n_evaluations_'); end
        function v = get.converged_(obj), v = obj.attribute('converged_'); end
        function v = get.n_subjects_(obj), v = obj.attribute('n_subjects_'); end
        function v = get.n_observations_(obj), v = obj.attribute('n_observations_'); end
        function v = get.eps_shrinkage_(obj), v = obj.attribute('eps_shrinkage_'); end
        function v = get.eps_shrinkage_vr_(obj), v = obj.attribute('eps_shrinkage_vr_'); end
        function v = get.loglik_is_(obj), v = obj.attribute('loglik_is_'); end
        function v = get.loglik_lin_(obj), v = obj.attribute('loglik_lin_'); end
        function v = get.ofv_lin_(obj), v = obj.attribute('ofv_lin_'); end
        function v = get.covariance_lin_ok_(obj), v = obj.attribute('covariance_lin_ok_'); end
        function v = get.nm_theta_(obj), v = obj.attribute('nm_theta_'); end
        function v = get.nm_theta_se_(obj), v = obj.attribute('nm_theta_se_'); end
        function v = get.nm_omega_(obj), v = obj.attribute('nm_omega_'); end
        function v = get.nm_omega_se_(obj), v = obj.attribute('nm_omega_se_'); end
        function v = get.nm_sigma_(obj), v = obj.attribute('nm_sigma_'); end
        function v = get.nm_sigma_se_(obj), v = obj.attribute('nm_sigma_se_'); end
        function v = get.nm_parameter_names_(obj), v = obj.attribute('nm_parameter_names_'); end
        function v = get.nm_bounds_message_(obj), v = obj.attribute('nm_bounds_message_'); end
        function v = get.nmtran_spec_(obj), v = obj.attribute('nmtran_spec_'); end
    end

    methods (Static)
        function obj = from_nmtran(varargin)
            %FROM_NMTRAN  Build the estimator from a NONMEM control stream: the model, the estimation method and every initial estimate it sets; the keywords set any other constructor parameter.
            obj = mojolearn.NonlinearMixedEffects(mojolearn.Model.construct_named('NonlinearMixedEffects.from_nmtran', varargin));
        end
    end

    methods

        function varargout = simulate(obj, varargin)
            %SIMULATE  The Python method simulate (keywords: AMT, EVID, MDV, RATE, CMT, SS, II, ADDL, COV, seed, n_replicates). Simulate the observations from the model, NaN at every record that is none (a dose, a reset, another event, a record MDV marks): subject random effects and residual errors are drawn with `seed`, using the fitted estimates when the model is fitted and the initial estimates otherwise. The records are given as for `fit` (ID, TIME and the keyword arrays). Returns float32 values in record order: shape (n_records,) when `n_replicates` is None, else (n_replicates, n_records), one row per replicate of the whole data set; replicate 0 equals the single simulation with the same seed.
            %   AMT: Dose amounts, one per record (array|None, default null).
            %   EVID: Event types, as fit's (array|None, default null).
            %   MDV: Missing dependent variable flags (array|None, default null).
            %   RATE: Infusion rates (array|None, default null).
            %   CMT: Dose compartments (array|None, default null).
            %   SS: Steady-state flags (array|None, default null).
            %   II: Interdose intervals (array|None, default null).
            %   ADDL: Additional doses (array|None, default null).
            %   COV: Covariates, one row per record (array|None, default null).
            %   seed: Seed of the random effects and residuals. Also takes a `RandomStream`: each call draws its next
            %     seed from the stream, so repeated calls differ in a reproducible sequence (int|estimator, default 0).
            %   n_replicates: Replicates of the whole data set drawn at once (NONMEM's $SIMULATION NSUBPROBLEMS); None:
            %     one (int|None, default null).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('simulate', varargin{:});
        end

        function varargout = to_nmtran(obj, varargin)
            %TO_NMTRAN  The Python method to_nmtran. The NONMEM control stream the model was read from, with its initial estimates replaced by the fitted ones, as a str. Raises ValueError for a model not made by `from_nmtran` and NotFittedError before fit.
            %   Returns text: The control stream with the final estimates, as UTF-8.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('to_nmtran', varargin{:});
        end
    end
end
