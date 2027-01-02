function varargout = profile_likelihood(varargin)
%PROFILE_LIKELIHOOD  The profile likelihood of a model's parameters (Raue and others 2009): each of them is held at the numbers of a grid while all the others are fitted again, and the rise of minus twice the log-likelihood over the best fit says how well the observations pin it. func answers the residuals, as optimize.least_squares takes them, and x is the fit. Returns a dict: grid, (K, num); profile, the rises; conf_low and conf_high, where each profile passes threshold, the chi-square quantile of conf_level with one degree of freedom, infinite on a side where it does not within the grid, or before a point at which the model has no finite numbers: the parameter is then not determined as far as the grid goes; and no number (NaN) where a grid that was given stands above threshold whole; slope, the profile's own slope in the held parameter; optima, the parameters fitted at every point; status, why each search ended, 1 by the gradient, 2 by the step, 3 by the fall, 0 at maxiter and -1 where the model has no finite numbers; x and cost, the fit the rises are measured from, searched again from the x given, and its sum of squares. A profile that is flat is a parameter that only a combination with others determines; one that stays low on a side is one for which the observations are too few. Every point of every profile is a problem of its own, and all of them are solved side by side on the device by Levenberg's and Marquardt's method in float64, started from the linear answer at x and looking at their neighbours' numbers as they go; after each fourth round the library reads one number, how many searches go on, which decides when it stops and no number of the answer: a parameter's profile is the same bits alone or beside others. parameters is read on the host. In a recording mojolearn.ops Session profile carries gradients to a grid that was given; x is where the search begins and has none. Arrays on a GPU are read where they lie, and the answers stay there. Example: of the residuals t - 1 and t - 3, x = 2: the rise at t is 2 (t - 2)^2, so the interval at 0.95 is 2 -+ 1.3859.
%   [grid, profile, conf_low, conf_high, slope, optima, status, x, cost, threshold] = mojolearn.sensitivity.profile_likelihood(func, x, parameters, grid, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     x: an array (F64). The fitted parameters, (P,), the numbers of all the program's inputs one after another.
%     parameters: an array (F64), optional. The places in x of the K parameters to profile, whole numbers from 0, read on the host; None: all.
%     grid: an array (F64), optional. The numbers each parameter is held at, a row each of 3 or more, ascending, (K, G), or (G,) for one parameter; None: num of them about x, as far as reach says.
%     bounds_lower: an array (F64), optional. The least number of each parameter, (P,), at most bounds_upper; None: none. Where a model has no numbers on a side, such as the logarithm of a rate below 0, a bound keeps the grid and the searches away.
%     bounds_upper: an array (F64), optional. The largest number of each parameter, (P,); None: none.
%     func: A UserObjective over a saved mojolearn.ops program that takes the parameters and answers the residuals, as optimize.least_squares takes it: each the model less the observation, over the observation's standard deviation (estimator|None, default null).
%     num: The points of a parameter's profile, an odd number of 3 or more, x in the middle (int, default 21).
%     reach: How far from x a profile goes to each side, as a share of the parameter's size (of 1 for a parameter that is 0), above 0. None: one and a half times the half width of the interval that the curvature at x gives for conf_level, the normal quantile times the standard error; and half the parameter's size where that is infinite, for a parameter that the observations at x do not determine. Never past a bound (float|None, default null).
%     conf_level: The confidence level, between 0 and 1 (float, default 0.95).
%     absolute_sigma: Whether the residuals are in units of the errors' standard deviation, so that a rise is that of the sum of their squares. False: that deviation is not known and is fitted at every point, and a rise is N times the logarithm of the sum over the fit's (bool, default true).
%     tol: Between 0 and 1: where a search ends, by the cosine between the residuals and their derivatives, the share of a step in the parameters, or that of a fall in the sum. 2^-20 at the least for a program that calls functions of the library, whose numbers are float32 (float, default 1e-10).
%     maxiter: The most rounds of the searches, which all take a round together, 1 or more (int, default 200).
%     rtol: Between 0 and 1: a singular value of the sensitivities up to this share of the largest counts as 0, and an eigenvalue of the Fisher matrix, its square, up to rtol squared. The default stands above the rounding of float32 sensitivities, which the integrators answer (float, default 1e-06).
%     device: Where the computation runs: None uses this library's device; another device is refused naming the library that serves it (str|None, default null).
%   Outputs, in this order: grid, profile, conf_low, conf_high, slope, optima, status, x, cost, threshold
%     grid: The numbers the parameters were held at, (K, G).
%     profile: The rise of minus twice the log-likelihood there, (K, G).
%     conf_low: The lower end of each interval, (K,), minus infinity where the profile does not pass threshold.
%     conf_high: The upper ends, (K,).
%     slope: The slope of the profile in the held parameter, (K, G).
%     optima: The parameters at each point, (K, G, P).
%     status: Why each search ended, (K, G), from -1 to 3.
%     x: The fit that the rises are measured from, (P,).
%     cost: The sum of its squared residuals, (1,).
%     threshold: The rise that ends an interval, (1,).
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('sensitivity.profile_likelihood'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('sensitivity.profile_likelihood', entry.spec, varargin{:});
end
