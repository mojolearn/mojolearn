classdef MLPClassifier < mojolearn.Model
%MLPCLASSIFIER  Multi-layer perceptron classifier, as scikit-learn's `MLPClassifier`. `y` is one class per row, or a label indicator of shape (n_samples, n_labels), 1 where the row has the label: the network then ends in one logistic output per label, `predict` returns such an indicator, `predict_proba` the probability of each label and `score` the share of rows whose every label is right.
%
%   m = mojolearn.MLPClassifier(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table of numeric and logical variables (a cell of numbers is read as its numbers; a text or categorical variable is refused).
%
%   Parameters (name-value; [] is Python's None):
%     hidden_layer_sizes: Width of each hidden layer; every width must be > 0 (int|tuple, default [100]).
%     activation: Hidden-layer activation (str, default "relu").
%     solver: Optimizer: 'adam' and 'sgd' take a step a minibatch; 'lbfgs' minimizes the loss of all rows at once by limited-memory BFGS (ten correction pairs, a backtracking line search), often the better choice for a small dataset. It stops when the largest absolute gradient is at most `tol`, after `max_iter` iterations, when more than `max_fun` evaluations of the loss were made, or when a step no longer lowers the loss. With 'lbfgs', `n_iter_` counts its iterations and `loss_curve_` holds the loss after each; `batch_size`, `shuffle`, `early_stopping` and the learning-rate, momentum and Adam parameters have no effect, as in scikit-learn, and `partial_fit` raises AttributeError. The rows are evaluated in blocks, so the memory it needs beyond the data does not grow with their number. It takes every `operand_format` except 'fp8', 'fp4', 'int4', 'mxfp8' and 'mxfp4', whose gradients are too coarse for it (ValueError); with 'bfloat16', 'float16', 'int8' and 'int15' the fit ends when a step no longer changes the rounded weights for the better (str, default "adam").
%     alpha: L2 penalty strength (>= 0) (float, default 0.0001).
%     batch_size: Minibatch size; 'auto' is ``min(200, n_samples)`` (int|str, default "auto").
%     learning_rate: Learning-rate schedule of the 'sgd' solver, as scikit-learn (str, default "constant").
%     learning_rate_init: Initial learning rate (> 0). `partial_fit` on a fitted model goes on with the optimizer that fit made, so a solver, learning rate, momentum or Adam parameter set since then is read by the next `fit`, as in scikit-learn (float, default 0.001).
%     power_t: Exponent of the 'invscaling' schedule (float, default 0.5).
%     max_iter: Maximum number of epochs (>= 1) (int, default 200).
%     shuffle: Shuffle the rows every epoch (bool, default true).
%     random_state: Seed of the weight initialization and the shuffle; None uses a fixed seed (0), so an unseeded fit gives the same result every run. Also takes a `RandomStream`: each fit draws its next seed from the stream, so repeated fits differ in a reproducible sequence, and inside a search, a cross-validation function or a meta-estimator every fit draws its own seed (an integer gives every fit the same seed). IterativeImputer, the conformal classes and the causal estimators give every fit of their estimator within one of their calls the same seed, as the per-step and per-fold copies of the libraries they follow each start from a copy of the generator; a Bagging sets its members' seeds from its own (int|None|estimator, default null).
%     tol: Tolerance of the stopping rule (float, default 0.0001).
%     verbose: Accepted for scikit-learn compatibility; nothing is printed and it does not change the result (the loss of every iteration is loss_curve_) (bool, default false).
%     warm_start: When True, a `fit` after the first starts from the fitted weights instead of new random ones. `loss_curve_`, `t_`, `best_loss_` and the count of epochs without improvement go on from the previous fit; `n_iter_` counts this fit's epochs; the optimizer starts anew (no momentum or Adam moments, the first learning rate). The shuffled orders go on too: they are the ones one longer fit would use, so with solver='sgd', momentum=0 and a constant learning rate two fits of k epochs give the weights of one fit of 2k, bit for bit. (In scikit-learn an integer `random_state` starts its orders again at every fit.) After solver='lbfgs' only the weights are carried. The features, hidden layers and outputs (for a classifier, the classes) must be the previous fit's, else ValueError. `partial_fit` goes on from the fitted state with or without it; for a classifier built with `warm_start=True` every `partial_fit` batch, too, must hold all of the classes, as in scikit-learn (without it a batch may hold any of them) (bool, default false).
%     momentum: Momentum of the 'sgd' solver (float, default 0.9).
%     nesterovs_momentum: Use Nesterov momentum with the 'sgd' solver (bool, default true).
%     early_stopping: When True, set `validation_fraction` of the training rows aside (stratified by class, drawn from `random_state`), score the network on them after every epoch, stop when that score has not improved by at least `tol` for `n_iter_no_change` epochs in a row, and keep the parameters of the best epoch. The score is the accuracy. Not available with `partial_fit` (bool, default false).
%     validation_fraction: The share of the training rows set aside for early stopping (rounded up to a whole number of rows, at least two). Read only with `early_stopping=True` (float, default 0.1).
%     beta_1: Adam's first-moment decay (float, default 0.9).
%     beta_2: Adam's second-moment decay (float, default 0.999).
%     epsilon: Adam's denominator term (float, default 1e-08).
%     n_iter_no_change: Epochs without `tol` improvement before stopping (int, default 10).
%     max_fun: The most evaluations of the loss solver='lbfgs' may make (at least 1): the fit stops after the iteration that passes it. Read only with that solver (int, default 15000).
%     numeric_mode: Numeric mode. None uses the library default (str|None, default null). Kernels exist for: identical, fast.
%     device: Where the model is fitted and predicts. None uses this installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU installation (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%     operand_format: Number format of the operands of the layer products in `fit`, `partial_fit`, `predict` and `predict_proba`. 'float32' (the default) multiplies float32 numbers. 'float64' computes the whole fit in IEEE double precision: the layer products, the activations, the loss, the gradients and the optimizer. The weights are then float64: `coefs_`, `intercepts_` and `loss_curve_` are float64, and predictions and probabilities are returned as float64. `X` and a numeric `y` are read as the float32 numbers they are given as, exactly, and the starting weights are the 'float32' fit's, exactly; `score` rounds the predictions to float32 for its metric. Each layer product is `linalg.matmul_fp64`'s: one sum in a fixed order, the order of the summed index, where a 'float32' fit adds in blocks, so a 'float64' fit is not the 'float32' fit in more digits. It gives the same bits on every device; on an Apple GPU, which has no double precision, it runs in software and is slow. `partial_fit` continues a model in the format it was fitted with: changing between 'float64' and another format on a fitted model raises ValueError. Every other value except 'float32' and 'float64' rounds each layer's inputs, weights and gradient to that format and multiplies the rounded values: 'fp8' is 8-bit floating-point codes (E4M3 for inputs and weights, E5M2 for gradients); 'fp4' is 4-bit floating-point codes (E2M1); 'float16' is IEEE half precision; 'bfloat16' is the upper 16 bits of a float32; 'int4' is integers from -7 to 7, 'int8' integers from -127 to 127 and 'int15' integers from -16383 to 16383; 'mxfp8' and 'mxfp4' are the elements of 'fp8' and 'fp4' with a scale of their own for every 32 elements (the block-scaled formats of `linalg.to_mxfp8` and `linalg.to_mxfp4`). Except for 'bfloat16', which has float32's range, and for those two, each rounded array has one power-of-two scale taken from its largest magnitude (for the integer formats too, where `linalg.quantize_int4`, `linalg.quantize_int8` and `linalg.quantize_int15` give each row its own); rounding is to nearest, ties to even, and a value past the format's largest becomes that largest value. With 'mxfp8' and 'mxfp4' the 32 elements lie along the sum of the product they enter, so an array that two products read in two directions is rounded from its float32 numbers once for each direction, and the two roundings can differ. The weights are rounded again after every step of the optimizer, and the rounding is treated as the identity when differentiating: every weight gets its gradient, one that became the format's largest value too. With 'int4' a value under an eighth of its array's largest magnitude can be rounded to 0. 'fp4', 'int4', 'int8' and 'int15' have no NaN: a NaN anywhere in an array makes every product of that array NaN; nor has 'mxfp4', where it makes its block of 32 NaN and every sum that block enters. The products of the floating-point formats are float32 sums; the products of the integer formats are exact integer sums, made float32 once. The stored weights, the intercepts, the activations, the softmax, the loss and the optimizer stay float32 in every reduced format, so a fit with a reduced format is not the 'float32' fit. The rounding and the sums are Mojolearn's own arithmetic, the same on every device, and no vendor's reduced-precision matrix hardware is used: in `identical` mode a fit gives the same weights, bit for bit, on Apple, NVIDIA and AMD GPUs and on the CPU. This is for studying training with reduced-precision operands; it is not hardware reduced-precision arithmetic. Up to 4096 rows of a `predict` or `predict_proba` call are rounded together, so a row's prediction can depend on the other rows of the call; with 'bfloat16', 'mxfp8' and 'mxfp4' it does not. The float32 sums are added in the order `linalg.matmul` adds them, not always a 'float32' fit's order, so the two fits can differ in the last bits even where the rounding changes no value. 'int8' adds at most 131072 products exactly, 'int15' at most 65536 and 'int4' at most 33554430: a layer with more inputs or outputs than that, or a larger batch, raises ValueError. Example: `MLPClassifier(hidden_layer_sizes=(64,), operand_format='fp8').fit(X, y)` (str, default "float32").
%   Methods: predict_log_proba
%   Fitted attributes (properties): classes_, n_iter_, loss_, best_loss_, validation_scores_, best_validation_score_, t_, loss_curve_, coefs_, intercepts_, n_layers_, out_activation_, fit_loop_, n_outputs_, n_features_in_
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        classes_  % Sorted class labels; after a fit on a label indicator, its column numbers.
        n_iter_  % Number of epochs run (with solver='lbfgs', of iterations; after a `warm_start=True` refit, by that fit alone).
        loss_  % Loss of the last epoch (with solver='lbfgs', of the fitted weights).
        best_loss_  % Lowest loss seen; None after a fit with `early_stopping=True` (see `best_validation_score_`).
        validation_scores_  % With `early_stopping=True`, the score of the held-out rows after each epoch: the accuracy. None without it.
        best_validation_score_  % With `early_stopping=True`, the best of `validation_scores_`: the epoch whose parameters the model keeps. None without it.
        t_  % Number of training samples seen.
        loss_curve_  % Loss of every epoch (with solver='lbfgs', after every iteration; the starting loss alone when it ran none).
        coefs_  % Weight matrix of each layer, (n_in, n_out): float32, or float64 for a model built with operand_format='float64'.
        intercepts_  % Bias vector of each layer: float32, or float64 for a model built with operand_format='float64'.
        n_layers_  % Number of layers, input and output included.
        out_activation_  % Output activation.
        fit_loop_  % The number of epochs the last fit ran and the time in milliseconds its epoch loop took, from the start of the first epoch to the end of the last.
        n_outputs_  % Number of outputs.
        n_features_in_  % Number of input features.
    end

    methods
        function obj = MLPClassifier(varargin)
            obj@mojolearn.Model('MLPClassifier', varargin{:});
        end

        function v = get.classes_(obj), v = obj.attribute('classes_'); end
        function v = get.n_iter_(obj), v = obj.attribute('n_iter_'); end
        function v = get.loss_(obj), v = obj.attribute('loss_'); end
        function v = get.best_loss_(obj), v = obj.attribute('best_loss_'); end
        function v = get.validation_scores_(obj), v = obj.attribute('validation_scores_'); end
        function v = get.best_validation_score_(obj), v = obj.attribute('best_validation_score_'); end
        function v = get.t_(obj), v = obj.attribute('t_'); end
        function v = get.loss_curve_(obj), v = obj.attribute('loss_curve_'); end
        function v = get.coefs_(obj), v = obj.attribute('coefs_'); end
        function v = get.intercepts_(obj), v = obj.attribute('intercepts_'); end
        function v = get.n_layers_(obj), v = obj.attribute('n_layers_'); end
        function v = get.out_activation_(obj), v = obj.attribute('out_activation_'); end
        function v = get.fit_loop_(obj), v = obj.attribute('fit_loop_'); end
        function v = get.n_outputs_(obj), v = obj.attribute('n_outputs_'); end
        function v = get.n_features_in_(obj), v = obj.attribute('n_features_in_'); end

        function varargout = predict_log_proba(obj, varargin)
            %PREDICT_LOG_PROBA  The Python method predict_log_proba. The natural log of predict_proba(X), shape (n_samples, n_classes), columns in the order of classes_; -inf where a probability is 0. float32, or float64 for a model built with operand_format='float64'. Raises NotFittedError before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('predict_log_proba', varargin{:});
        end
    end
end
