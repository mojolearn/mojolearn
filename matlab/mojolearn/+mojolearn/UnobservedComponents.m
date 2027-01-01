classdef UnobservedComponents < mojolearn.Model
%UNOBSERVEDCOMPONENTS  Structural time-series model: level, trend, seasonal, cycle, autoregressive and regression components, fitted by maximum likelihood. The model has at most 16 states: one each for the level and the trend, the seasonal period less one, two for each harmonic of a frequency seasonal, two for the cycle, the autoregressive order, and one a regressor with mle_regression=False. The observations are held on the host, one copy of a tensor when the model is made, and copied to the device for a fit.
%
%   m = mojolearn.UnobservedComponents(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%
%   Parameters (name-value; [] is Python's None):
%     endog: The series: (nobs,), (nobs, 1) or (n_series, nobs); NaN marks a missing observation (array, required).
%     level: A specification name ('irregular', 'local level', 'local linear trend', 'smooth trend', 'deterministic constant', 'deterministic trend', 'local linear deterministic trend', and without an irregular component 'random walk', 'random trend', 'random walk with drift', 'fixed intercept', 'fixed slope', or their short names), which sets the level, the trend and the irregular component whatever their switches say; or True to build them from the switches. A model with no stochastic component gets an irregular one, as in statsmodels: at the defaults it is the irregular component alone (y = noise). False with a trend adds a deterministic level, as statsmodels does (bool|str, default false).
%     trend: Include a trend (with level=False a deterministic level is added, as statsmodels adds it) (bool, default false).
%     seasonal: The seasonal period (at least 2); the state has at most 16 entries (int|None, default null).
%     freq_seasonal: Seasonal components in the frequency domain, a list of dicts: 'period' the seasonal period (at least 2, a fraction allowed), 'harmonics' how many of its harmonics (by default half the period, rounded down). Each harmonic is two states (list|None, default null).
%     cycle: Include a cycle, whose frequency (in radians a step) is estimated between the bounds of cycle_period_bounds (bool, default false).
%     autoregressive: The order of a stationary autoregressive component; None or 0 for none (int|None, default null).
%     exog: Regressors, (nobs, k_exog) or a vector for one, at most 16 columns: their coefficients are fitted with the model. With several series the rows are the same for each, or n_series * nobs rows, each series' in turn (array|None, default null).
%     irregular: Include the irregular component, the observation's own noise. A model with no other stochastic component gets it (bool, default false).
%     stochastic_level: Whether the level has its own noise (with level=True) (bool, default false).
%     stochastic_trend: Whether the trend has its own noise (with level=True) (bool, default false).
%     stochastic_seasonal: Whether the seasonal has its own noise (bool, default true).
%     stochastic_freq_seasonal: Whether each entry of freq_seasonal has its own noise, a list of bools of the same length; None gives every one noise (list|None, default null).
%     stochastic_cycle: Whether the cycle has its own noise (bool, default false).
%     damped_cycle: Whether the cycle is damped, by a factor a step estimated between 0 and 1 (bool, default false).
%     cycle_period_bounds: The shortest and the longest period of the cycle, in steps; None is (2, inf). The search for the frequency starts in the middle of the frequencies they allow (tuple|None, default null).
%     mle_regression: Whether the coefficients of exog are parameters of the likelihood (True), named beta.x1 on in param_names, or states with a diffuse start (False), the last ones of smoothed_state. At each point of the search the parameters' form solves for them, so start_params' values of them do not change the fit. As states, their covariances in the first steps, before the observations determine them, are those of the regressors centred and scaled (bool, default true).
%     use_exact_diffuse: False: the log-likelihood leaves out the first observations, one per diffuse state, as statsmodels' default does. True: it is the exact diffuse one, in which every observation counts; nobs_effective is then nobs, aic and bic count the diffuse states among the parameters, and the filter's kept covariances leave out their diffuse part (bool, default false).
%     device: Where the computation runs: None uses this installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU installation (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%   Methods: forecast
%   Fitted attributes (properties): params, cov_params_default, bse, param_names, llf, aic, bic, nobs_effective, mle_retvals, nobs, smoothed_state, smoothed_state_cov, forecasts_error, resid, forecasts_error_cov, kalman_gain, predicted_state, predicted_state_cov, llf_obs, smoothed_state_disturbance, model
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        params  % The fitted parameters per series, in the order of param_names ((n_params,) in Python for one series).
        cov_params_default  % The covariance of the parameters, of the kind fit(cov_type=...) asked, in the order of param_names: (n_series * n_params) x n_params, one matrix a series in turn. Present only with a cov_type.
        bse  % The parameters' standard errors, the square roots of cov_params_default's diagonal ((n_params,) in Python for one series). Present only with a cov_type.
        param_names  % The names of the parameters, those in the model: the variances sigma2.irregular, sigma2.level, sigma2.trend, sigma2.seasonal, sigma2.freq_seasonal_period(harmonics), sigma2.cycle and sigma2.ar, then frequency.cycle, damping.cycle, ar.L1 on and beta.x1 on.
        llf  % The log-likelihood at params, per series (a float in Python for one series): the states but the autoregression's start diffuse and the first observations, one per diffuse state, add nothing, as statsmodels' default; with use_exact_diffuse=True every observation counts.
        aic  % -2 llf + 2 n_params, per series; with use_exact_diffuse=True the diffuse states are counted among the parameters, as in statsmodels.
        bic  % -2 llf + n_params log(nobs_effective), per series, the parameters counted as aic counts them.
        nobs_effective  % The number of steps less the number of diffuse states (the burn-in), missing observations counted, per series; with use_exact_diffuse=True the number of steps.
        mle_retvals  % The optimizer's record per series, the dict {'iterations', 'converged'} of Python as two columns: iterations, then converged (1.0 when the simplex met its tolerance).
        nobs  % The observations per series.
        smoothed_state  % The smoothed states, (n_series * k_states) x nobs row-major as Python's (k_states, nobs) or (n_series, k_states, nobs): the level, the trend, the seasonal states, the frequency seasonals', the cycle's two, the autoregression's, the regressors' (mle_regression=False).
        smoothed_state_cov  % Their covariances, (n_series * k_states * k_states) x nobs row-major as Python's (k_states, k_states, nobs) or (n_series, k_states, k_states, nobs). A state that no observation reaches (the last one of a frequency seasonal of an even period with every harmonic) keeps an unbounded variance from its diffuse start; the part given is what its noise adds, 0 without noise, where statsmodels gives its prior's 1e6.
        forecasts_error  % The innovation of each step of the filter at the fitted variances, the observation minus its one-step-ahead prediction (NaN at a missing observation), statsmodels' (k_endog, nobs) per series: n_series x nobs. Present only with fit(return_innovations=True).
        resid  % The model residuals, the same values as forecasts_error, statsmodels' (nobs,) for one series, (n_series, nobs) for several. Present only with fit(return_innovations=True).
        forecasts_error_cov  % The variance of each innovation, Z P Z' + H with P the predicted state covariance, statsmodels' (k_endog, k_endog, nobs) per series: n_series x nobs. Present only with fit(return_innovations=True).
        kalman_gain  % statsmodels' Kalman gain of each step, T P Z' F^-1 (the gain into the next predicted state; 0 at a missing observation), (k_states, k_endog, nobs) per series: (n_series * k_states) x nobs. Present only with fit(return_gain=True).
        predicted_state  % The predicted state of steps 0 to nobs (the approximate diffuse prior's mean first, the prediction past the sample last), statsmodels' (k_states, nobs + 1) per series: (n_series * k_states) x (nobs + 1). Present only with fit(return_predicted=True).
        predicted_state_cov  % Their covariances, statsmodels' (k_states, k_states, nobs + 1) per series: (n_series * k_states * k_states) x (nobs + 1). Present only with fit(return_predicted=True).
        llf_obs  % Each step's term of the exact diffuse log-likelihood at the fitted variances, (nobs,) for one series, (n_series, nobs) for several; 0 in the diffuse burn-in steps and at a missing observation, so the terms sum to llf. Present only with fit(return_loglik_terms=True).
        smoothed_state_disturbance  % The smoothed state disturbances E[eta_t | y] of the states with noise in their order (the level, the trend, the first seasonal state, both states of a harmonic or a cycle, the first autoregressive one: statsmodels' k_posdef), 0 at the last step, statsmodels' (k_posdef, nobs) per series: (n_series * k_posdef) x nobs. Present only with fit(return_smoothed_disturbance=True).
        model  % The model that was fitted.
    end

    methods
        function obj = UnobservedComponents(varargin)
            obj@mojolearn.Model('UnobservedComponents', varargin{:});
        end

        function v = get.params(obj), v = obj.attribute('params'); end
        function v = get.cov_params_default(obj), v = obj.attribute('cov_params_default'); end
        function v = get.bse(obj), v = obj.attribute('bse'); end
        function v = get.param_names(obj), v = obj.attribute('param_names'); end
        function v = get.llf(obj), v = obj.attribute('llf'); end
        function v = get.aic(obj), v = obj.attribute('aic'); end
        function v = get.bic(obj), v = obj.attribute('bic'); end
        function v = get.nobs_effective(obj), v = obj.attribute('nobs_effective'); end
        function v = get.mle_retvals(obj), v = obj.attribute('mle_retvals'); end
        function v = get.nobs(obj), v = obj.attribute('nobs'); end
        function v = get.smoothed_state(obj), v = obj.attribute('smoothed_state'); end
        function v = get.smoothed_state_cov(obj), v = obj.attribute('smoothed_state_cov'); end
        function v = get.forecasts_error(obj), v = obj.attribute('forecasts_error'); end
        function v = get.resid(obj), v = obj.attribute('resid'); end
        function v = get.forecasts_error_cov(obj), v = obj.attribute('forecasts_error_cov'); end
        function v = get.kalman_gain(obj), v = obj.attribute('kalman_gain'); end
        function v = get.predicted_state(obj), v = obj.attribute('predicted_state'); end
        function v = get.predicted_state_cov(obj), v = obj.attribute('predicted_state_cov'); end
        function v = get.llf_obs(obj), v = obj.attribute('llf_obs'); end
        function v = get.smoothed_state_disturbance(obj), v = obj.attribute('smoothed_state_disturbance'); end
        function v = get.model(obj), v = obj.attribute('model'); end

        function varargout = forecast(obj, varargin)
            %FORECAST  The Python method forecast (keywords: steps, signal_only, exog). Forecast the next `steps` values (at least 1) past the end of the fitted sample from each series' last filtered state, as statsmodels' forecast does. Returns float32 of shape (steps,) for one series, (n_series, steps) for several. Raises before fit.
            %   steps: The number of steps past the sample to forecast, at least 1 (int, default 1).
            %   signal_only: Leave the regressors' part, exog times its coefficients, out of the forecasts, as predict
            %     does (bool, default false).
            %   exog: The regressors of the steps forecast, (steps, k_exog), the same for every series, or steps rows a
            %     series in turn. Required when the model has exog, refused otherwise (array|None, default null).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('forecast', varargin{:});
        end
    end
end
