function varargout = pino_fit_backward(varargin)
%PINO_FIT_BACKWARD  The gradient of a number in the weights pino_fit answers, given its gradient in them as grad_out, in what the fit was given: the first weights, the functions x, the solutions y, sample_weight and the learning rate, float32. The arguments are pino_fit's with grad_out. The fit is run again and every step of Adam is taken backward, as network_fit_backward does, with its memory and its refusals; a grid of three axes is refused, for its convolutions have no second derivative. Each of grad_y and grad_sample_weight is absent where its array is not given. In a recording Session pino_fit's weights carry these gradients by it.
%   [grad_weights, grad_x, grad_y, grad_sample_weight, grad_learning_rate] = mojolearn.neuralops.pino_fit_backward(weights, grad_out, x, n_modes, in_channels, out_channels, hidden_channels, residual, y, sample_weight, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     weights: an array (F32). The operator's weights as one run of numbers, as pino_init and pino_fit answer them: the arrays of nn.FNO's state_dict one behind another; then the equation's coefficients.
%     grad_out: an array (F32). The gradient in the answer of the function this is the backward of, of its shape.
%     x: an array (F32). The input functions by their values on a regular grid, (functions, in_channels, *grid), the coordinates of its points as channels where the answer depends on the place.
%     n_modes: an array (I64). The frequencies each spectral convolution keeps along each axis of the grid, 1 to 3 numbers: along every axis but the last n is even and keeps -n/2 to n/2 - 1, along the last n keeps 0 to n // 2.
%     y: an array (F32), optional. The solutions on the grid, (functions, out_channels, *grid).
%     sample_weight: an array (F32), optional. The weight of each function's row of y, (functions,). None: 1.
%     in_channels: The input functions, the coordinates given as channels among them (int, required).
%     out_channels: The output functions (int, required).
%     hidden_channels: The width of the blocks (int, required).
%     residual: The equation, as what is zero where it holds: a UserObjective over a saved program of the functions x, (functions, in_channels, *grid), and the operator's answer, (functions, out_channels, *grid), and last, where the weights hold coefficients, those as one row. It answers an array with a row, of one axis or more, for each function. Its derivatives are the program's own, by differences of neighbours on the grid or by the Fourier transform; conditions at the boundary are columns of the answer too. Capture it on a few functions: it is run on any number (estimator|None, default null).
%     n_layers: The number of blocks (int, default 4).
%     lifting_channel_ratio: The lifting passes through this many times hidden_channels, with a GELU; 0 is one linear map (float, default 2.0).
%     projection_channel_ratio: The projection passes through this many times hidden_channels, with a GELU; 0 is one linear map (float, default 2.0).
%     use_channel_mlp: Whether each block has a channel MLP behind its spectral convolution: two pointwise maps with a GELU between (bool, default true).
%     channel_mlp_expansion: The channel MLP's hidden channels, as this many times hidden_channels, above 0 (float, default 0.5).
%     channel_mlp_skip: What is added to the channel MLP's answer, of the block's input: 'linear', a pointwise map of it; 'identity', itself; 'soft-gating', each channel times a weight of its own, which starts at 1 (str, default "soft-gating").
%     fno_skip: What is added to the spectral convolution's answer: 'linear', 'identity' or 'soft-gating', as channel_mlp_skip (str, default "linear").
%     residual_weight: The factor of the residual's mean square in the loss, not negative (float, default 1.0).
%     condition_weight: The factor of the mean square against y in the loss, not negative; sample_weight weighs the rows of y's side against one another (float, default 1.0).
%     epochs: The passes over the collocation points, or over an operator's functions; at least 1 (int, default 1000).
%     batch_size: The most that one step of Adam takes, drawn anew each epoch: collocation points, beside every point of x; or an operator's functions. Where it does not divide them some step has fewer, and its loss is the mean over those. None is all of them (int|None, default null).
%     learning_rate: Adam's step size, positive (beta 0.9 and 0.999, eps 1e-8) (float, default 0.001).
%     random_state: The seed of the first weights, of the points drawn and of the order of the batches. None is the fixed seed 0: the same call gives the same numbers on every run and every device. Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a reproducible sequence (int|None|estimator, default null).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: grad_weights, grad_x, grad_y, grad_sample_weight, grad_learning_rate
%     grad_weights: The gradient in the first weights, (count,).
%     grad_x: The gradient in the functions, of x's shape.
%     grad_y: With y: the gradient in the solutions, of y's shape.
%     grad_sample_weight: With sample_weight: the gradient in the functions' weights, of its shape.
%     grad_learning_rate: The gradient in learning_rate, (1,).
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('neuralops.pino_fit_backward'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('neuralops.pino_fit_backward', entry.spec, varargin{:});
end
