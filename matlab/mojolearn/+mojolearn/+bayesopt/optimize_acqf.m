function varargout = optimize_acqf(varargin)
%OPTIMIZE_ACQF  The q points where an acquisition function is largest within bounds, BoTorch's optimize_acqf(acq_function, bounds, q, num_restarts, raw_samples): raw_samples points of a scrambled Sobol sequence are evaluated, and from the best num_restarts of them the bounded L-BFGS method of optimize.minimize is run, all side by side with exact gradients. With sequential=True the points are found one after another, those before pending, which costs less for many points, and acq_value is (q,): the function at each point when it was found, given the ones before it. On a GPU the arrays and the points stay there; what is read on the host to steer the search is the function's settings (24 numbers and two bounds an outcome), one value a raw sample and five numbers a restart each round, and acq_value is answered from it. Returns candidates, (q, d), and acq_value, the value there; with return_best_only=False every search's, (num_restarts, q, d) and (num_restarts,), and with return_acq_values=False candidates alone. Differences from BoTorch: nothing of the caller's is called, so the arguments that take a function, and constraints beyond the bounds, are None only; a time limit is refused, since the answer would then depend on the machine.
%   [candidates, acq_value] = mojolearn.bayesopt.optimize_acqf(acq_function, bounds, q, num_restarts, raw_samples, options, inequality_constraints, equality_constraints, nonlinear_inequality_constraints, fixed_features, post_processing_func, batch_initial_conditions, return_best_only, gen_candidates, sequential, acq_function_sequence, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     acq_function: an array (F64). The acquisition function: an object of this module, or the float64 array it holds.
%     bounds: an array (F64). The lower bounds of the variables, then the upper ones, (2, d).
%     batch_initial_conditions: an array (F32), optional. Starts of your own, (count, q, d), beside the raw samples; the best num_restarts of all are taken.
%     q: How many points, found together (int, required).
%     num_restarts: The searches, from the best of the raw samples; they run side by side (int, required).
%     raw_samples: The points of a scrambled Sobol sequence that the starts are chosen from. None: 512, or none where batch_initial_conditions are given (int|None, default null).
%     options: Settings of the search by name, which win over the arguments of the same name: maxiter, seed, and batch_limit, how many searches BoTorch runs at a time, which changes no answer: here they all run side by side. Another key is refused (dict|None, default null).
%     inequality_constraints: Linear constraints on the points: None only; optimize.minimize takes them over a saved program of acqf_value (None, default null).
%     equality_constraints: As inequality_constraints: None only (None, default null).
%     nonlinear_inequality_constraints: As inequality_constraints: None only (None, default null).
%     fixed_features: Variables held at a value: None only; optimize_acqf_discrete chooses among points that hold them (None, default null).
%     post_processing_func: A function of the points: None only (None, default null).
%     return_best_only: Whether to answer the best search's points alone (bool, default true).
%     gen_candidates: A search of the caller's own: None only, the bounded L-BFGS method (None, default null).
%     sequential: Whether to find the q points one after another (bool, default false).
%     acq_function_sequence: A function for each point: None only; one call a function does the same, with the points found so far as its X_pending (None, default null).
%     ic_generator: A maker of starts: None only; batch_initial_conditions takes the starts themselves (None, default null).
%     timeout_sec: A limit of time: None only, because the answer would depend on the machine; maxiter bounds the work the same way on every one (None, default null).
%     return_acq_values: Whether to answer acq_value too (bool, default true).
%     return_full_tree: False only: no function here adds points of its own to those it is asked for (bool, default false).
%     retry_on_optimization_warning: Accepted for BoTorch's callers: a search here ends without a warning, so there is none to begin again after (bool, default true).
%     seed: The seed of the sequence, from 0 to 2**32 - 1; None is a fixed one, so a call without it gives the same answer every time. Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a reproducible sequence (int|None|estimator, default null).
%     maxiter: The most iterations of one search (int, default 200).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: candidates, acq_value
%     candidates: The points, (q, d), or every search's, (num_restarts, q, d).
%     acq_value: The acquisition function there: a number, one a search, or with sequential=True one a point.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('bayesopt.optimize_acqf'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('bayesopt.optimize_acqf', entry.spec, varargin{:});
end
