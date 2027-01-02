function varargout = identifiability(varargin)
%IDENTIFIABILITY  Whether a fitted model's observations determine each of its parameters, in words: what to ask before trusting a calibration. func answers the residuals and x is the fit, as profile_likelihood takes them, whose profiles of all the parameters this runs. Returns a dict with a text for each parameter in verdict: 'identifiable', its profile passes the chi-square threshold of conf_level on both sides; 'practically unidentifiable', it does not as far as reach says, though every direction that holds the parameter moves the residuals: more or better observations would do; 'structurally suspect', it does not, and at x a direction that holds the parameter, or the parameter itself, moves no residual: no number of such observations would do, and the model is to be written in the combination that is seen; 'undetermined', the model or its derivatives have no finite numbers at x. reason says which side stays open and with which parameter it moves. Beside them stand the numbers they rest on: conf_low and conf_high, the ends of the profiles' intervals, standard_errors and null_share by the curvature at x, partner, the parameter it is most correlated with (-1 for a model of one), partner_correlation, and the rank of the sensitivities. What it says is of the model near x and as far as the profiles go: a structural proof is an algebraic one. The verdicts are made on the host from seven numbers a parameter, which come there in one copy; the other arrays stay on the device. Example: of a model that sees the product of its two parameters alone both are 'structurally suspect', each the other's partner with the correlation -1.
%   [conf_low, conf_high, standard_errors, null_share, partner, partner_correlation, rank, verdict, reason] = mojolearn.sensitivity.identifiability(func, x, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     x: an array (F64). The fitted parameters, (P,), the numbers of all the program's inputs one after another.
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
%   Outputs, in this order: conf_low, conf_high, standard_errors, null_share, partner, partner_correlation, rank, verdict, reason
%     conf_low: The lower end of each parameter's interval, (P,), minus infinity where its profile stays under the threshold.
%     conf_high: The upper ends, (P,).
%     standard_errors: The standard errors by the curvature at x, (P,), infinite for a parameter with a share of an unseen direction. With absolute_sigma=False they are times the fitted standard deviation of the residuals, the root of their mean square at x.
%     null_share: Each parameter's share of the directions that move no residual, (P,), from 0 to 1, the parameters in units of what they move.
%     partner: The place of the parameter each is most correlated with, (P,); -1 for a model of one.
%     partner_correlation: That correlation, (P,).
%     rank: How many combinations of the parameters the residuals see at x, (1,); -1 for derivatives that are not finite.
%     verdict: The verdicts, (P,).
%     reason: Why, a sentence each, (P,).
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('sensitivity.identifiability'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('sensitivity.identifiability', entry.spec, varargin{:});
end
