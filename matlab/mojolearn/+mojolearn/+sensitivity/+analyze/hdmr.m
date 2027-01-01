function varargout = hdmr(varargin)
%HDMR  Sensitivity indices from any sample, of dependent variables too, by a high-dimensional model representation (SALib.analyze.hdmr.analyze; Li and others 2010): Y less its mean is fitted by a sum of functions of one variable, of pairs and of triples, each a combination of the m + 3 cubic B-splines of m intervals over a variable's range, or of their products. Of each term Sa is the variance of its function over that of Y, Sb the covariance of its function with the others', which is 0 for independent variables, and S the covariance of its function with Y. The terms stand in the order of their variables: (0), (1), ..; (0, 1), (0, 2), ..; (0, 1, 2), ... ST of a variable is the sum of S over the terms that hold it. Each of K draws takes R of the points, none twice; the indices are the means over the draws, each *_conf the normal quantile of alpha times their standard deviation, and select counts the draws in which an F test at the level alpha tells the term from nothing. The functions of one variable are fitted together, with the penalty lambdax on their squared coefficients; then each pair by itself to what is left, and each triple to what is left after the pairs. maxorder above the count of variables is that count. Em is the fitted expansion itself, the mean over the draws, which hdmr_emulate evaluates at new points. In a recording mojolearn.ops Session Sa, Sb, S, ST and the sums carry gradients to Y and X. Differences from SALib: the functions of one variable are solved for at once, which is where its sweeps come to rest, so maxiter takes its default alone; R None is half of the points, or all with K=1; the draws are this library's stream, the same on every device; Em is one array of numbers. Groups are not served. problem is a small table that is read on the host. Example: Y = x1 + 2 x2 of independent uniform variables has S near [0.2, 0.8].
%   [Sa, Sa_conf, Sb, Sb_conf, S, S_conf, ST, ST_conf, select, Sa_sum, Sa_sum_conf, Sb_sum, Sb_sum_conf, S_sum, S_sum_conf, Em] = mojolearn.sensitivity.analyze.hdmr(problem, X, Y, maxorder, maxiter, m, K, R, alpha, lambdax, print_to_console, seed, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     problem: an array (F64). The problem the sample was made for: a ProblemSpec, or the table mojolearn.sensitivity.problem answers, (D, 6).
%     X: an array (F64). The sample, one row a run of the model, (rows, D).
%     Y: an array (F64). One value of the model for each row of the sample, (rows,).
%     maxorder: The most variables of a term: 1, 2 or 3 (int, default 2).
%     maxiter: Must be 100: the functions of one variable are solved for at once, without sweeps (int, default 100).
%     m: The intervals of the B-splines over a variable's range (int, default 2).
%     K: The draws; with 1 the intervals are not numbers (int, default 20).
%     R: The points of a draw; None: half of them, or all with K=1 (int|None, default null).
%     alpha: The confidence level of the intervals and of the F test, between 0 and 1 (float, default 0.95).
%     lambdax: The penalty on the squared coefficients, above 0. The coefficients are of splines that add up to 6 at every point (float, default 0.01).
%     print_to_console: Must be False: nothing is printed (bool, default false).
%     seed: The seed of the bootstrap's draws; None is this library's fixed seed. A seed gives the same draws on the CPU and on every GPU. Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a reproducible sequence (int|None|estimator, default null).
%     device: Where the computation runs: None uses this library's device; another device is refused naming the library that serves it (str|None, default null).
%   Outputs, in this order: Sa, Sa_conf, Sb, Sb_conf, S, S_conf, ST, ST_conf, select, Sa_sum, Sa_sum_conf, Sb_sum, Sb_sum_conf, S_sum, S_sum_conf, Em
%     Sa: The structural index of each term, (T,).
%     Sa_conf: The half widths of their intervals.
%     Sb: The correlative index of each term, (T,).
%     Sb_conf: The half widths of their intervals.
%     S: The total contribution of each term, (T,).
%     S_conf: The half widths of their intervals.
%     ST: The total index of each variable, (D,).
%     ST_conf: The half widths of their intervals.
%     select: The draws in which the F test takes each term, (T,).
%     Sa_sum: The sum of Sa over the terms, (1,).
%     Sa_sum_conf: The half width of its interval.
%     Sb_sum: The sum of Sb over the terms, (1,).
%     Sb_sum_conf: The half width of its interval.
%     S_sum: The sum of S over the terms, (1,).
%     S_sum_conf: The half width of its interval.
%     Em: The emulator, (1 + 2 D + P,): the mean of Y, the least and the largest number of each variable, and the P coefficients of the B-splines: D (m + 3) of the functions of one variable, then (m + 3)^2 for each pair and (m + 3)^3 for each triple; the means over the draws. hdmr_emulate takes it.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('sensitivity.analyze.hdmr'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('sensitivity.analyze.hdmr', entry.spec, varargin{:});
end
