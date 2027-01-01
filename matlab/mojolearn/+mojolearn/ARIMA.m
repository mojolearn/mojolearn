classdef ARIMA < mojolearn.Model
%ARIMA  Batched ARIMA and seasonal ARIMA fitted by maximum likelihood.
%
%   m = mojolearn.ARIMA(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%
%   Parameters (name-value; [] is Python's None):
%     order: Non-seasonal AR order, differencing and MA order (tuple, default [0, 0, 0]).
%     seasonal_order: Seasonal AR order, differencing, MA order and period (tuple, default [0, 0, 0, 0]).
%     trend: The deterministic trend, as statsmodels' ARIMA takes it: 'n' none, 'c' a constant, 't' a linear trend in time, 'ct' both, 'ctt' both and the square of time, or a list whose entry j, when above 0, includes the power j of time ([1, 1, 0, 1] is a constant, t and t cubed). None is 'c' without differencing and 'n' with it. Time is trend_offset (1) at the first observation and goes on past the last one in a forecast. The powers of time are regressors of the model, whose errors follow the ARIMA process: their coefficients come first in beta_, and in a model with d = 1 the term t is a drift. A power below d + D is refused, the constant with it, since differencing removes it: where d + D is 1, 't' fits what a constant of the differenced series would (str|list|None, default null).
%     enforce_stationarity: True: the fit searches the stationary autoregressive terms alone. False: any, as they are, explosive ones too. The model then has no distribution to start from, so its state starts unknown and the likelihood leaves out as many more values as the state has terms, max(p + s P, q + s Q + 1), as statsmodels does: compare llf_, aic_ and bic_ only between fits of one kind. The first predictions' errors have no bound then (bool, default true).
%     enforce_invertibility: True: the fit searches the invertible moving-average terms alone. False: any, as they are; the search then stays on the side of the unit circle it starts on where both fit alike (bool, default true).
%     concentrate_scale: True: sigma2 is no parameter of the search but its best value at the others, found by the filter itself, so the search has one direction fewer. The model is the same one, and params_ and sigma2_ hold the variance found. method='css' does so either way (bool, default false).
%     trend_offset: The time of the first observation, from which the powers of time in trend count; the default is 1. It moves the fitted constant and coefficients, not the predictions of a model that holds every lower power (int, default 1).
%     dates: Must be None: the observations are named by their position (None, default null).
%     freq: Must be None: the observations are named by their position (None, default null).
%     missing: Must be 'none': a NaN in y is a missing observation in its place (str, default "none").
%     validate_specification: Must be True: the orders and the trend are always checked (bool, default true).
%     simple_differencing: How a model with d or D above 0 is fitted. True: y and exog are differenced first, and the model of the differences is fitted; predictions of the first d + D * s values are NaN, and a value next to a missing one is lost with it. False: the filter keeps the differences in its state, started diffuse, and works on y itself, as statsmodels' SARIMAX does by default: every value is predicted, a missing value (NaN) costs only itself, and a series that ends in a gap can be forecast. Without missing values both have the same likelihood. False needs method='ml' (bool, default true).
%     method: What the fit maximizes. 'ml': the exact Gaussian likelihood. 'css': the conditional one, which minimizes the conditional sum of squares: the first p + s P values of the differenced series are taken as given, the innovations before them as 0, e_t is the one-step error of each later value, and with S the sum of the m squared errors sigma2 is S / m and llf_ is -m / 2 (log(2 pi) + log(S / m) + 1). 'css-ml': the exact likelihood, started from the 'css' optimum. aic_ and bic_ are built on llf_, so compare them only between fits of one method, and for 'css' of one p + s P (its likelihood counts the values after them) (str, default "ml").
%     maxiter: L-BFGS iteration cap, at least 1 (int, default 1000).
%     verbose: Accepted for compatibility with cuML; nothing is printed and it does not change the result (bool, default false).
%     output_type: Must be None (cuML's array-type selector is not supported) (None, default null).
%     numeric_mode: Numeric mode for this model (``'identical'`` or ``'fast'``); None uses the process default (str|None, default null). Kernels exist for: identical, fast.
%     device: Where the model is fitted and predicts: None uses this installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU installation (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%     devices: Distinct GPU indices to spread this estimator's fit and predictions over (the first the root); None runs on one device. The answers are the one-device answers. A CPU library does not read it (list|tuple|None, default null).
%     series_per_shard: With devices given: the series each device task fits and predicts (whole series ranges); None: 1 (int|None, default null).
%   Methods: forecast, predict_interval, forecast_interval
%   Fitted attributes (properties): y_, exog_, params_, x_, x0_, llf_, n_iter_, retcode_, aic_, bic_, n_exog_, n_obs_, batch_size_, complexity_, fx_, mu_, beta_, ar_, ma_, sar_, sma_, sigma2_, fittedvalues_, resid_, k_, input_copied_
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        y_  % The fitted series, one row per series.
        exog_  % The fitted exogenous regressors (empty when fit had none).
        params_  % Fitted parameters per series, packed as mu, beta, ar, ma, sar, sma, then sigma2.
        x_  % The optimum in the coordinates the optimizer works in, in the same packing: the autoregressive and moving-average terms unconstrained, the columns of a time trend scaled by powers of two and centred.
        x0_  % The starting point, in x_'s packing and coordinates.
        llf_  % Log-likelihood at the fitted parameters.
        n_iter_  % L-BFGS iterations per series.
        retcode_  % 0 when the series converged.
        aic_  % 2 N - 2 llf.
        bic_  % log(T) N - 2 llf, T the observations left after differencing.
        n_exog_  % Number of exogenous regressors (0 without exog).
        n_obs_  % Number of observations of the fitted y.
        batch_size_  % Number of series of the fitted y.
        complexity_  % N, the parameter count per series.
        fx_  % The objective at the optimum, per series.
        mu_  % Intercepts of the differenced series' recursion, as statsmodels' SARIMAX intercept: the series' mean is mu_ divided by 1 minus the sum of the AR coefficients (times the same of the seasonal ones), where statsmodels' ARIMA reports that mean as const. Raises AttributeError when the model has no intercept.
        beta_  % Regression coefficients: the trend's powers of time in ascending order, then the regressors of exog. Raises AttributeError when the model has neither.
        ar_  % AR coefficients (zero-width when p is 0).
        ma_  % MA coefficients (zero-width when q is 0).
        sar_  % Seasonal AR coefficients (zero-width when P is 0).
        sma_  % Seasonal MA coefficients (zero-width when Q is 0).
        sigma2_  % Innovation variance.
        fittedvalues_  % The one-step in-sample predictions of every fitted observation, one row per series (statsmodels' ARIMAResults.fittedvalues): the values predict(0, n_obs) returns. With simple_differencing=True the first d + D * s values of an integrated model are NaN; with False they are the predictions of a filter that does not know the level yet, as statsmodels' are.
        resid_  % The residuals, y minus fittedvalues_, one row per series (statsmodels' ARIMAResults.resid).
        k_  % 1 with an intercept, 0 without.
        input_copied_  % Whether fit had to copy y to reach float32 C order.
    end

    methods
        function obj = ARIMA(varargin)
            obj@mojolearn.Model('ARIMA', varargin{:});
        end

        function v = get.y_(obj), v = obj.attribute('y_'); end
        function v = get.exog_(obj), v = obj.attribute('exog_'); end
        function v = get.params_(obj), v = obj.attribute('params_'); end
        function v = get.x_(obj), v = obj.attribute('x_'); end
        function v = get.x0_(obj), v = obj.attribute('x0_'); end
        function v = get.llf_(obj), v = obj.attribute('llf_'); end
        function v = get.n_iter_(obj), v = obj.attribute('n_iter_'); end
        function v = get.retcode_(obj), v = obj.attribute('retcode_'); end
        function v = get.aic_(obj), v = obj.attribute('aic_'); end
        function v = get.bic_(obj), v = obj.attribute('bic_'); end
        function v = get.n_exog_(obj), v = obj.attribute('n_exog_'); end
        function v = get.n_obs_(obj), v = obj.attribute('n_obs_'); end
        function v = get.batch_size_(obj), v = obj.attribute('batch_size_'); end
        function v = get.complexity_(obj), v = obj.attribute('complexity_'); end
        function v = get.fx_(obj), v = obj.attribute('fx_'); end
        function v = get.mu_(obj), v = obj.attribute('mu_'); end
        function v = get.beta_(obj), v = obj.attribute('beta_'); end
        function v = get.ar_(obj), v = obj.attribute('ar_'); end
        function v = get.ma_(obj), v = obj.attribute('ma_'); end
        function v = get.sar_(obj), v = obj.attribute('sar_'); end
        function v = get.sma_(obj), v = obj.attribute('sma_'); end
        function v = get.sigma2_(obj), v = obj.attribute('sigma2_'); end
        function v = get.fittedvalues_(obj), v = obj.attribute('fittedvalues_'); end
        function v = get.resid_(obj), v = obj.attribute('resid_'); end
        function v = get.k_(obj), v = obj.attribute('k_'); end
        function v = get.input_copied_(obj), v = obj.attribute('input_copied_'); end

        function varargout = forecast(obj, varargin)
            %FORECAST  The Python method forecast (keywords: steps, level). Forecast every fitted series steps values past its end: forecast(steps, exog=None), steps required. exog gives the future regressors, shape (n_series, steps, n_exog), and is required when the fit had exog and refused when it had none. Returns a float32 array of shape (n_series, steps) (a vector for one series); with level its prediction interval too (forecast_interval). Raises NotFittedError before fit.
            %   steps: Forecast horizon, a whole number of at least 1 (a whole float such as 3.0 is taken) (int,
            %     required).
            %   level: A confidence level between 0 and 1 whose prediction interval to return with the forecasts, as
            %     forecast_interval does; None returns the forecasts alone (float|None, default null).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('forecast', varargin{:});
        end

        function varargout = predict_interval(obj, varargin)
            %PREDICT_INTERVAL  The Python method predict_interval (keywords: start, end, level). The predictions predict(start, end, exog) returns with a central prediction interval of probability level about each: the prediction plus and minus a normal quantile of the prediction error's standard deviation. Inside the series the predictions are one step ahead and the deviation is that of the fitted noise; j steps past its end the variance is the noise variance times the sum of the squares of the first j moving-average weights of the whole model, its differences included. For a series with missing values, with simple_differencing=False and, without differences, with enforce_stationarity=False, the variance is the filter's own at each step: wider after a gap, infinite while the model's state is still unknown. The fitted coefficients, the trend's and exog's too, count as known, as in statsmodels' conf_int. Returns (mean, lower, upper), each float32 of shape (n_series, end - start). Raises ValueError for a level outside (0, 1) and as predict does, NotFittedError before fit.
            %   start: First index to predict (int, default 0).
            %   end: Index to stop before; None means n_obs. Must be greater than start (int|None, default null).
            %   level: The probability the interval covers, between 0 and 1 (float, default 0.95).
            %   Returns mean: The point predictions, (n_series, end - start).
            %   Returns lower: The lower bounds, in the shape of mean.
            %   Returns upper: The upper bounds, in the shape of mean.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('predict_interval', varargin{:});
        end

        function varargout = forecast_interval(obj, varargin)
            %FORECAST_INTERVAL  The Python method forecast_interval (keywords: steps, level). The forecasts forecast(steps, exog) returns with the prediction interval of predict_interval about each. Returns (mean, lower, upper), each float32 of shape (n_series, steps). Raises ValueError for a level outside (0, 1) and as forecast does, an error before fit.
            %   steps: Forecast horizon, a whole number of at least 1 (int, required).
            %   level: The probability the interval covers, between 0 and 1 (float, default 0.95).
            %   Returns mean: The point forecasts, (n_series, steps).
            %   Returns lower: The lower bounds, in the shape of mean.
            %   Returns upper: The upper bounds, in the shape of mean.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('forecast_interval', varargin{:});
        end
    end
end
