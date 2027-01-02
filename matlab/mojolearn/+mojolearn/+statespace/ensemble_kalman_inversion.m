function varargout = ensemble_kalman_inversion(varargin)
%ENSEMBLE_KALMAN_INVERSION  Ensemble Kalman inversion: the parameters of a model from what it should answer, without a derivative of the model. func is a program of the parameters, (p,), that answers m numbers, and y those that were observed, with noise of observation_covariance. Each iteration evaluates the model at every member of the ensemble, in one launch, and moves the members toward y as an observation of ensemble_kalman_filter does, with the covariance observation_covariance / h. The members stay in the span of the first ones, so initial_ensemble, draws of what was known of the parameters, decides what can be found; with fewer members than parameters give localization, or more members. With step_size=None the lengths h are chosen by the members' misfits (the data misfit controller) and end at the sum 1, where for a linear model the members of method='etkf' have the mean and the covariance of the posterior; with a step_size, max_iter iterations of that length go on toward the least squares solution, which takes the misfit below the noise: end them with tol=1. In a recording mojolearn.ops Session x and ensemble carry gradients in y, initial_ensemble, args and observation_covariance, through the lengths the misfits choose too. Returns an EnsembleInversionResult: x, the members' mean, ensemble, misfit, time, nit and status. On a GPU the arrays stay there, and a few numbers are looked at on the host: those of ensemble_kalman_filter, and the three of an iteration's misfits where they choose its length or tol ends the iterations. With a step_size and tol 0 the record of the misfits is copied once, at the end. Example: for the model 2 x with y = [4], the noise's variance 1, the members [-1] and [1] and one step of length 1 with method='etkf', x is [16/9].
%   [x, ensemble, misfit, time, nit, status] = mojolearn.statespace.ensemble_kalman_inversion(func, initial_ensemble, y, observation_covariance, args, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     initial_ensemble: an array (F64). The first members, one a row, (members, p): draws of what was known of the parameters.
%     y: an array (F64). What was observed, (m,).
%     observation_covariance: an array (F64). The covariance of the observations' noise, (n_dim_obs, n_dim_obs), symmetric and positive definite, or a variance for each observation, (n_dim_obs,). Of a matrix the mean of it and its transpose is read. With localization, variances.
%     args: an array (F64), optional. Numbers for the program's second input, (k,).
%     localization_distances: an array (F64), optional. The distance from each parameter to each observation, (p, m), with localization_radius. None: every observation moves every parameter.
%     func: The model: a UserObjective whose program takes the parameters, (p,), and, if it needs them, args, and answers m numbers. It may call functions of the library, such as a solver (estimator|None, default null).
%     method: 'enkf' gives each member the observation with a draw of its noise; 'etkf' moves the members by the symmetric transform, without draws (str, default "enkf").
%     step_size: The length h of every iteration: the observations count with the covariance observation_covariance / h. None: each length is chosen by the misfits, and the iterations end where the lengths add up to 1 (float|None, default null).
%     max_iter: The most iterations; with a step_size and tol 0, how many are made (int, default 50).
%     tol: The iterations end before one whose misfit is at most this; 1 is where the model fits y as well as the noise lets it. 0: they do not end by it (float, default 0.0).
%     inflation: What the members' deviations from their mean are multiplied by before each observation, at least 1; their covariance grows by its square. 1: nothing (float, default 1.0).
%     localization_radius: With localization_distances: the radius c of gaspari_cohn's taper, by which an observation counts less the farther it is, and from 2 c on not at all (float|None, default null).
%     random_state: The seed of every draw, at least 0; None is a fixed one, so a call without it gives the same answer every time. Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a reproducible sequence (int|None|estimator, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: x, ensemble, misfit, time, nit, status
%     x: The mean of the last members, (p,).
%     ensemble: The last members, (members, p).
%     misfit: Before each iteration the square of observation_covariance^(-1/2) (y - the mean of the model's answers) over m; about 1 where the model fits y as well as the noise lets it.
%     time: The sum of the iterations' lengths.
%     nit: The iterations made.
%     status: 0: max_iter iterations of step_size, or the lengths add up to 1; 1: max_iter was reached before they did; 2: the misfit is at most tol.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('statespace.ensemble_kalman_inversion'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('statespace.ensemble_kalman_inversion', entry.spec, varargin{:});
end
