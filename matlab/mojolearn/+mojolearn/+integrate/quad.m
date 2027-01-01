function varargout = quad(varargin)
%QUAD  Integrate a function of one variable from a to b (SciPy's quad: QUADPACK). func is a mojolearn.optimize.UserObjective over a saved mojolearn.ops program that takes x, then args' numbers, and answers one value. Returns the integral and an estimate of its error, float64. The range is halved where the error is largest, each interval by the 21 point Gauss-Kronrod rule, and the sums are extrapolated, which serves an integrable singularity at an end (qags); an infinite range is changed to (0, 1] and takes the 15 point rule (qagi); points cut the range first (qagp). weight multiplies the integrand: 'cos' by cos(wvar x) and 'sin' by sin(wvar x), whose oscillations are integrated exactly against a polynomial through the function's points (qawo), and up to one infinite limit cycle by cycle, the sums extrapolated (qawf: epsabs alone counts there); 'cauchy' by 1 / (x - wvar), a principal value (qawc); 'alg' by (x - a)^alpha (b - x)^beta with wvar = (alpha, beta), 'alg-loga', 'alg-logb' and 'alg-log' also by log(x - a), log(b - x) and both (qaws). The points of a round are evaluated together, on the GPU one thread each, and summed in one order, so every device gives the same bits. Example: the program of x^2 from 0 to 4 gives 21.33333. With complex_func=True the program answers two values, the real and the imaginary part, and the integral and the error are complex. The integral is computed in 64-bit arithmetic. A number written in the program (scale's factor, full's value, the exponent of pow, add's alpha) keeps its float64 digits; an array made with Session.tensor is float32, so pass a constant that needs more digits with full or in args, which takes float64. Where the tolerance is not met SciPy's IntegrationWarning text is raised as a UserWarning, or with full_output=True returned as the last value. The integrand is evaluated on the library's device, a thread a node of a rule; which intervals are halved next is decided on the host from each round's sums, and the answer, two numbers, is made there.
%   [y, abserr, infodict, message] = mojolearn.integrate.quad(func, a, b, args, full_output, epsabs, epsrel, limit, points, weight, wvar, wopts_momcom, wopts_chebmo, maxp1, limlst, complex_func, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     args: an array (F64), optional. Numbers for the inputs of the program after the variables of integration, in their order. Read on the host, which hands them to every round.
%     points: an array (F64), optional. Points where the integrand is difficult (a singularity, a jump): the range is cut there first, on the host.
%     wvar: an array (F64), optional. The weight's numbers: omega of 'cos' and 'sin', the pole of 'cauchy', or (alpha, beta), each above -1, of the 'alg' weights. Read on the host.
%     wopts_chebmo: an array (F64), optional. The second of wopts: infodict's chebmo, (25, maxp1), a column a halving. The moments given are not made again; None: every call makes its own. Read on the host.
%     func: The integrand: a UserObjective whose program takes the variables of integration, then args' numbers (estimator|None, default null).
%     a: The lower limit; it may be infinite, and above b (float, required).
%     b: The upper limit; it may be infinite (float, required).
%     full_output: Also return how the integration went (bool, default false).
%     epsabs: The absolute tolerance (float, default 1.49e-08).
%     epsrel: The relative tolerance (float, default 1.49e-08).
%     limit: The most intervals the range is cut into (int, default 50).
%     weight: The weight function: None, 'cos', 'sin', 'alg', 'alg-loga', 'alg-logb', 'alg-log' or 'cauchy' (str|None, default null).
%     wopts_momcom: The first of wopts, SciPy's saved moments of an earlier call with 'cos' or 'sin', the same omega and a range as long: infodict's momcom, the halvings whose moments are saved (int, default 0).
%     maxp1: With 'cos' or 'sin' over a finite range and full_output: the halvings whose moments infodict's chebmo holds, at least 1. The value does not change the integral (int, default 50).
%     limlst: With 'cos' or 'sin' up to an infinite limit: the most cycles summed, at least 3 (int, default 50).
%     complex_func: The integrand is complex: the program answers two values, the real and the imaginary part, each an integral of its own (bool, default false).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: y, abserr, infodict, message
%     y: The integral, float64 (complex128 with complex_func).
%     abserr: An estimate of its absolute error, float64 (complex128 with complex_func: that of each part).
%     infodict: With full_output: neval (evaluations of the program), last (the intervals), and lists of limit places whose first last ones are the intervals' ends alist and blist, integrals rlist and errors elist, and iord, their positions from 0 by falling error; with points also pts, level and ndin. For an infinite range the ends are those of the changed variable. With 'cos' or 'sin' also nnlog, each interval's halvings, momcom, the halvings whose moments were made, and chebmo, (25, maxp1), the moments; up to an infinite limit instead neval, lst (the cycles) and lists of limlst places: rslst, erlst and ierlst, the cycles' integrals, errors and codes (0 met its share of the tolerance, 1 limit was reached, 2 rounding, 3 a difficult point, 4 the extrapolation did not converge, 5 probably divergent). With complex_func two such dicts, real and imag, each with its message where there is one.
%     message: With full_output, where the tolerance was not met: why, in SciPy's words.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('integrate.quad'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('integrate.quad', entry.spec, varargin{:});
end
