function varargout = network_fit_backward(varargin)
%NETWORK_FIT_BACKWARD  The gradient of a number in the weights network_fit answers, given its gradient in them as grad_out, in what the fit was given: the first weights, the points x, the values y, sample_weight, an operator's functions and the learning rate, float32. The arguments are network_fit's with grad_out. The fit is run again and every step of Adam is taken backward, each asking the loss's second derivative along one direction, so the equation's program must be of operations whose gradient can itself be differentiated; another is refused by its name. Which points a refinement adds, the points that are drawn and the order of the batches are held as the fit had them. It keeps 16 bytes for each weight and step, or, where the device does not hold that, checkpoints every few epochs and the steps between them; it raises MemoryError where one epoch's steps do not fit. Each of grad_x, grad_y and grad_sample_weight is absent where its array is not given, grad_functions without layer_sizes_branch. In a recording Session network_fit's weights carry these gradients by it.
%   [grad_weights, grad_x, grad_y, grad_sample_weight, grad_functions, grad_learning_rate] = mojolearn.neuralops.network_fit_backward(weights, grad_out, layer_sizes, layer_sizes_branch, layer_sizes_trunk, functions, x, y, sample_weight, y_derivative, residual, derivatives, lower, upper, collocation, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     weights: an array (F32). The network's weights as one run of numbers, as network_init and network_fit answer them: of each layer its weight, (inputs, outputs), then its bias, the branch's layers first; of an operator one more bias; then the equation's coefficients.
%     grad_out: an array (F32). The gradient in the answer of the function this is the backward of, of its shape.
%     layer_sizes: an array (I64), optional. For a function of the coordinates, the sizes of the network's layers: the coordinates of a point, the hidden widths, the outputs.
%     layer_sizes_branch: an array (I64), optional. For an operator, in the place of layer_sizes, the sizes of the branch net's layers: the sensors a function is given at, the hidden widths, and layer_sizes_trunk's last number.
%     layer_sizes_trunk: an array (I64), optional. For an operator, the sizes of the trunk net's layers: the coordinates of a point, the hidden widths, and the width the two nets meet in.
%     functions: an array (F32), optional. With layer_sizes_branch: the input functions, each by its values at the sensors, (functions, sensors).
%     x: an array (F32), optional. The points whose values are given, (points, coordinates), as network_fit's.
%     y: an array (F32), optional. The values at x, as network_fit's.
%     sample_weight: an array (F32), optional. The weight of each point of x, (points,). None: 1.
%     y_derivative: an array (I64), optional. What y holds at each point of x, as network_fit's.
%     derivatives: an array (I64), optional. The derivatives the equation reads, a row each: the coordinates it is taken in, one after another, -1 to fill a shorter row. [[0, -1], [1, 1]] is du/dx0 and d2u/dx1^2; a line of numbers is first derivatives. None: the equation reads the values alone.
%     lower: an array (F32), optional. The least value of each coordinate, (coordinates,), for the points that are drawn.
%     upper: an array (F32), optional. The greatest value of each coordinate, (coordinates,).
%     collocation: an array (F32), optional. The collocation points to begin with, (points, coordinates), as network_fit's.
%     residual: The equation, as what is zero where it holds: a UserObjective over a saved program. The program takes matrices: the points, (points, coordinates), the network's values, (points, outputs), then each of derivatives, of the values' shape, and last, where the weights hold coefficients, those as one row; it answers a row a point, a column an equation. For an operator it takes the functions first, and the values, the derivatives and the answer are (functions, points). Capture it on a few points: it is run on any number (estimator|None, default null).
%     activation: What stands between the layers: 'tanh', 'sin' or 'silu', each smooth, for the equation reads its derivatives. The last layer is linear; an operator's trunk has the activation after its last layer too (str, default "tanh").
%     n_collocation: The points drawn between lower and upper where collocation is not given; at least 1 (int, default 1000).
%     sampler: How the points are drawn: 'uniform', 'latin_hypercube' (one point in each of as many slices of every coordinate) or 'sobol' (scrambled; its numbers are best for a power of two) (str, default "latin_hypercube").
%     refine_every: After every so many epochs the points where the equation holds worst are added (residual-based adaptive refinement): of refine_candidates fresh points the refine_count with the largest squared residual. 0 adds none (int, default 0).
%     refine_count: The points a refinement adds (int, default 10).
%     refine_candidates: The points a refinement chooses among, at least refine_count (int, default 1000).
%     residual_weight: The factor of the residual's mean square in the loss, not negative (float, default 1.0).
%     condition_weight: The factor of the mean square against y in the loss, not negative; sample_weight weighs the rows of y's side against one another (float, default 1.0).
%     epochs: The passes over the collocation points, or over an operator's functions; at least 1 (int, default 1000).
%     batch_size: The most that one step of Adam takes, drawn anew each epoch: collocation points, beside every point of x; or an operator's functions. Where it does not divide them some step has fewer, and its loss is the mean over those. None is all of them (int|None, default null).
%     learning_rate: Adam's step size, positive (beta 0.9 and 0.999, eps 1e-8) (float, default 0.001).
%     random_state: The seed of the first weights, of the points drawn and of the order of the batches. None is the fixed seed 0: the same call gives the same numbers on every run and every device. Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a reproducible sequence (int|None|estimator, default null).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: grad_weights, grad_x, grad_y, grad_sample_weight, grad_functions, grad_learning_rate
%     grad_weights: The gradient in the first weights, (count,).
%     grad_x: With x: the gradient in the points, of x's shape.
%     grad_y: With y: the gradient in the values, of y's shape.
%     grad_sample_weight: With sample_weight: the gradient in the weights of the points, of its shape.
%     grad_functions: With layer_sizes_branch: the gradient in the functions, of their shape.
%     grad_learning_rate: The gradient in learning_rate, (1,).
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('neuralops.network_fit_backward'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('neuralops.network_fit_backward', entry.spec, varargin{:});
end
