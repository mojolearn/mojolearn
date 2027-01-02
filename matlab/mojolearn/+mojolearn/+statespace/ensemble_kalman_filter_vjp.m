function varargout = ensemble_kalman_filter_vjp(varargin)
%ENSEMBLE_KALMAN_FILTER_VJP  The gradients of a number in the observations, the initial ensemble, the covariances and args, given its gradient in the ensembles that ensemble_kalman_filter answers, or with smooth=True in those of ensemble_kalman_smoother: the vector-Jacobian product, the draws held. The arguments are the filter's, with grad_ensembles of the shape of its ensembles. The filter is run again and its steps taken backward, each through its analysis and by one reverse sweep a member through the programs. A gradient in a covariance given as a matrix is symmetric. The noise enters by the root of transition_covariance, which has no derivative at 0: a matrix must be positive definite, or ValueError is raised, and the gradient in a variance 0 is infinite where the variance moves anything. Returns grad_X, grad_initial_ensemble, grad_observation_covariance and, where given, grad_transition_covariance and grad_args, each of its argument's shape. On a GPU the single numbers of the filter are looked at on the host, those of a step twice, for it is made again on the way back. Example: with an observation of the state itself of variance 1, the members [-1] and [1], X = [[3]] and method='etkf', the mean of the members moves by 2/3 with X: grad_ensembles = [[[0.5], [0.5]]] gives grad_X = [[2/3]].
%   [grad_X, grad_initial_ensemble, grad_observation_covariance, grad_transition_covariance, grad_args] = mojolearn.statespace.ensemble_kalman_filter_vjp(X, initial_ensemble, grad_ensembles, observation_functions, observation_covariance, transition_functions, transition_covariance, args, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     X: an array (F64). The observations, one a step, (n_timesteps, n_dim_obs), or (n_filters, n_timesteps, n_dim_obs) for that many filters at once; a vector is one number a step. A row that holds a NaN is missing.
%     initial_ensemble: an array (F64). The members at the first observation, one a row, (members, n_dim_state), the same for every filter, or (n_filters, members, n_dim_state). Draws of a mean and a covariance are stats.multivariate_normal.rvs'.
%     grad_ensembles: an array (F64). The number's gradient in the ensembles answered, of their shape.
%     observation_covariance: an array (F64). The covariance of the observations' noise, (n_dim_obs, n_dim_obs), symmetric and positive definite, or a variance for each observation, (n_dim_obs,). Of a matrix the mean of it and its transpose is read. With localization, variances.
%     transition_covariance: an array (F64), optional. The covariance of the noise each transition adds, (n_dim_state, n_dim_state), symmetric and positive semidefinite, or a variance for each number of the state, (n_dim_state,). Of a matrix the mean of it and its transpose is read. None: no noise. It is the additive inflation too.
%     args: an array (F64), optional. Numbers for the programs' second input, (k,) for every step, or (steps, k), a row a step, the last one held after its end: row t is given to the observation of step t and to the transition that leaves it.
%     localization_distances: an array (F64), optional. The distance from each number of the state to each observation, (n_dim_state, n_dim_obs), with localization_radius. None: every observation moves every number.
%     observation_functions: What is observed of a state: a UserObjective whose program takes the state, (n_dim_state,), and, if it needs them, args, and answers n_dim_obs numbers, without noise. It may call functions of the library (estimator|None, default null).
%     transition_functions: The next state: a UserObjective whose program takes what the observation's takes and answers n_dim_state numbers, without noise. None: the state stays as it is but for transition_covariance's noise (estimator|None, default null).
%     method: 'enkf' gives each member the observation with a draw of its noise; 'etkf' moves the members by the symmetric transform, without draws (str, default "enkf").
%     inflation: What the members' deviations from their mean are multiplied by before each observation, at least 1; their covariance grows by its square. 1: nothing (float, default 1.0).
%     localization_radius: With localization_distances: the radius c of gaspari_cohn's taper, by which an observation counts less the farther it is, and from 2 c on not at all (float|None, default null).
%     random_state: The seed of every draw, at least 0; None is a fixed one, so a call without it gives the same answer every time. Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a reproducible sequence (int|None|estimator, default null).
%     smooth: Whether grad_ensembles is the gradient in the smoother's ensembles (bool, default false).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: grad_X, grad_initial_ensemble, grad_observation_covariance, grad_transition_covariance, grad_args
%     grad_X: The gradient in X, of its shape; 0 in a missing row.
%     grad_initial_ensemble: The gradient in initial_ensemble, of its shape, summed over the filters that share it.
%     grad_observation_covariance: The gradient in observation_covariance, of its shape.
%     grad_transition_covariance: With transition_covariance: the gradient in it, of its shape.
%     grad_args: With args: the gradient in them, of their shape.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('statespace.ensemble_kalman_filter_vjp'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('statespace.ensemble_kalman_filter_vjp', entry.spec, varargin{:});
end
