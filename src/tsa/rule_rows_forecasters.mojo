# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE FORECASTERS (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_forecasters(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods | the form |
the fitted attribute | the parameters | the statement).

  tsa/rules_series.mojo      the forecasts through the fit that made them: the theta models and ETS there, ARIMA and AutoARIMA in
                             rules_series_arima.mojo, GARCH in rules_series_garch.mojo, UnobservedComponents in
                             rules_series_components.mojo, ExponentialSmoothing in rules_series_smoothing.mojo (lane w1120: its
                             fit's own initial state, with the gauge that state is in fixed), the intervals' bounds in
                             rules_series_bounds.mojo
  tsa/rules_prophet.mojo     ProphetForecaster.predict through its MAP fit (the form `prophet`, which writes its own
                             programs: the model's design at the fit's times and at the times asked)
  forecast                   VAR.forecast in the observations it starts from: y_t = sum of A_i y_(t - i), the terms of time and the
                             intercept being constants of the fit (below)
  tsa/rules_stl.mojo         STL's parts in its series, through its fit (lane w1249; the statement parts, a frame of its own)
  seqmc/rules_hmm.mojo       GaussianHMM's likelihoods and posteriors in its observations (lane w1268)
  statespace/rules_filters.mojo  the Kalman filters' states, covariances, innovations and likelihoods in the observations (lane w1249)

WHICH UNIT COMPILES IT: `series`, which holds the member families FORECAST_X, SEQMC and STATESPACE; it answers for ARIMA, the theta
models and ETS too, whose families are the unit nnmodels': one frame (capi/split/front/autograd/rule_rows.mojo `_beside`). The single
library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation; the loops are over a forecast's steps and lags, when a rule is bound. State: none.
Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from seqmc.rules_hmm import hmm_reads, hmm_state, hmm_words  # lane w1268
from statespace.rules_filters import filters_serve, filters_state  # lane w1249
from tsa.rules_prophet import prophet_rule, prophet_words  # lane w1120: its MAP fit's own parameters
from tsa.rules_series import member_series_rule, member_series_words, series_serves
from tsa.rules_stl import parts_rule  # lane w1249

comptime FORECASTER_LINES: StaticString = """
VAR.forecast|stated||#coefs|forecast
Theta.predict,OptimizedTheta.predict,DynamicTheta.predict,DynamicOptimizedTheta.predict,AutoTheta.predict,Theta.predict_interval,OptimizedTheta.predict_interval,DynamicTheta.predict_interval,DynamicOptimizedTheta.predict_interval,AutoTheta.predict_interval,Theta.forecast,OptimizedTheta.forecast,DynamicTheta.forecast,DynamicOptimizedTheta.forecast,AutoTheta.forecast,Theta.forecast_interval,OptimizedTheta.forecast_interval,DynamicTheta.forecast_interval,DynamicOptimizedTheta.forecast_interval,AutoTheta.forecast_interval|stated||model,initial_smoothed,alpha,theta,#texts model_|theta
ETS.predict,ETS.predict_interval,ETS.forecast,ETS.forecast_interval|stated||model,damped,season_length,alpha,beta,gamma,phi,#texts model_|smoothing
ARIMA.predict,ARIMA.forecast,ARIMA.predict_interval,ARIMA.forecast_interval|stated||order,seasonal_order,trend,method,simple_differencing,enforce_stationarity|arima
AutoARIMA.predict,AutoARIMA.forecast,AutoARIMA.predict_interval,AutoARIMA.forecast_interval|stated||#whole order_|arima
GARCH.forecast|stated||p,o,q,mean,dist,power,lags,x,hold_back,rescale|garch
UnobservedComponents.forecast,UnobservedComponents.predict|stated||level,trend,irregular,stochastic_level,stochastic_trend,seasonal,freq_seasonal,cycle,autoregressive,exog,use_exact_diffuse|components
ExponentialSmoothing.predict,ExponentialSmoothing.forecast,ExponentialSmoothing.score,ExponentialSmoothing.get_level,ExponentialSmoothing.get_trend,ExponentialSmoothing.get_season|stated||seasonal,seasonal_periods,start_periods,initialization_method,ts_num|holtwinters
STL.seasonal,STL.trend,STL.resid|stated||period,seasonal,trend,low_pass,seasonal_deg,trend_deg,low_pass_deg,robust,seasonal_jump,trend_jump,low_pass_jump|parts
KalmanFilter.filter|stated||transition_matrices,observation_matrices,transition_covariance,observation_covariance,transition_offsets,observation_offsets,initial_state_mean,initial_state_covariance,n_dim_state|filtered
KalmanFilter.smooth|stated||transition_matrices,observation_matrices,transition_covariance,observation_covariance,transition_offsets,observation_offsets,initial_state_mean,initial_state_covariance,n_dim_state|smoothed
KalmanFilter.loglikelihood|stated||transition_matrices,observation_matrices,transition_covariance,observation_covariance,transition_offsets,observation_offsets,initial_state_mean,initial_state_covariance,n_dim_state|likelihood
ExtendedKalmanFilter.filter|stated||transition_functions,observation_functions,transition_model,observation_model,dt,sensor_position,transition_covariance,observation_covariance,initial_state_mean,initial_state_covariance|filtered
ExtendedKalmanFilter.loglikelihood|stated||transition_functions,observation_functions,transition_model,observation_model,dt,sensor_position,transition_covariance,observation_covariance,initial_state_mean,initial_state_covariance|likelihood
UnscentedKalmanFilter.filter|stated||transition_functions,observation_functions,transition_model,observation_model,dt,sensor_position,transition_covariance,observation_covariance,initial_state_mean,initial_state_covariance,alpha,beta,kappa|filtered
UnscentedKalmanFilter.loglikelihood|stated||transition_functions,observation_functions,transition_model,observation_model,dt,sensor_position,transition_covariance,observation_covariance,initial_state_mean,initial_state_covariance,alpha,beta,kappa|likelihood
GaussianHMM.score,GaussianHMM.score_samples,GaussianHMM.predict_proba|stated||#startprob_|states
ProphetForecaster.predict|prophet||growth,seasonality_mode,changepoint_prior_scale,seasonality_prior_scale,holidays_prior_scale,n_changepoints,holidays,#params_,#changepoints_t_|
"""


def _forecast(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """VAR's recursion from the last observations given."""
    var y = s.arg(String("X"))
    if y < 0:
        y = s.arg(String("y"))
    if y < 0 or s.p.rank(y) != 2 or call.out_shape.ndim != 2 or len(s.others) != 1:
        return -1
    var steps = call.out_shape.d[0]
    var width = call.out_shape.d[1]
    var lags = s.p.dim(s.others[0], 0) // max(width, 1)
    var n = s.p.dim(y, 0)
    if s.p.dim(y, 1) != width or lags < 1 or lags > n:
        return -1
    var held = s.others[0]
    var coefs = s.hold(held)
    var lines = List[Int]()  # the last `lags` observations, then the forecasts, each (1, width)
    for k in range(lags):  # small-loop(the lags)
        lines.append(s.p.narrow(y, 0, n - lags + k, 1))
    for _ in range(steps):  # driver-loop: over the forecast's steps, each of which reads the ones before it
        var made = -1
        for i in range(lags):  # small-loop(the lags)
            var a = s.p.transpose(s.p.narrow(coefs, 0, i * width, width))
            var term = s.p.matmul(lines[len(lines) - 1 - i], a)
            made = term if made < 0 else s.p.add(made, term)
        lines.append(made)
    var answers = List[Int]()
    for k in range(steps):  # small-loop(the forecast's steps)
        answers.append(lines[lags + k])
    return s.p.join(answers, 0)


struct ForecasterRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 9 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return FORECASTER_LINES

    @staticmethod
    def words(name: String) raises -> String:
        var dot = name.find(".")
        var owner = String(name[byte=:dot]) if dot > 0 else name.copy()
        var own = prophet_words(owner) + hmm_words(owner)  # lane w1120: ProphetForecaster
        if own.byte_length() > 0:
            return own^
        return member_series_words(name)  # (a forecaster's methods, with a rule or without)

    @staticmethod
    def owns(form: String) -> Bool:
        # lane w1120: Prophet's predict reads the model's own design at two time vectors and its fit's own parameters,
        # so its rule writes every program itself (the times it is given are no matrix of rows)
        return form == "prophet"

    @staticmethod
    def whole(call: RuleCall, mut r: RuleBuild, columns: List[String]) raises -> Bool:
        return prophet_rule(call, r)

    @staticmethod
    def states_whole(word: String) -> Bool:
        return word == "parts" or series_serves(word)

    @staticmethod
    def stated_whole(call: RuleCall, mut r: RuleBuild, word: String, state: Int, given: Int) raises -> Bool:
        return parts_rule(call, r, given) if word == "parts" else member_series_rule(call, r, word, state, given)

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        if word == "forecast" and call.out_shape.ndim == 2:
            names.append(String("coefs"))
            dims.append([call.whole("#coefs", 0), call.out_shape.d[1]])
        return hmm_reads(call, names, dims) if word == "states" else True

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        if word == "states":
            return hmm_state(call, s)
        return filters_state(call, s, word) if filters_serve(word) else _forecast(call, s)

    @staticmethod
    def output_of(word: String) -> Int:
        return -1 if word == "filtered" or word == "smoothed" or word == "states" else 0  # (the means, the covariances and what stands between)


def rule_rows_forecasters(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the forecasters' classes to one question of the rule door (module note)."""
    return member_rows_of[ForecasterRules](operation, ask, made)
