classdef RNNClassifier < mojolearn.Model
%RNNCLASSIFIER  Elman RNN sequence classifier: recurrent layers under a linear head. y holds one class label per sequence, or a label indicator of shape (n_samples, n_labels): the head then has one logistic output per label, the loss is the binary cross-entropy summed over the labels, and predict returns 0 or 1 for each label.
%
%   m = mojolearn.RNNClassifier(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table of numeric and logical variables (a cell of numbers is read as its numbers; a text or categorical variable is refused).
%
%   Parameters (name-value; [] is Python's None):
%     hidden_size: Size of the hidden state of each recurrent layer (int, default 16).
%     num_layers: Number of stacked recurrent layers (int, default 1).
%     optimizer: Optimizer, with PyTorch's update rule and defaults (str, default "adam").
%     learning_rate: Learning rate, used when `lr_schedule` is None (float, default 0.001).
%     batch_size: Minibatch size (capped at n_samples) (int, default 32).
%     max_epochs: Number of passes over the data (int, default 10).
%     shuffle: Reshuffle the rows every epoch (bool, default true).
%     random_state: Seed of the weight initialization and the shuffle; None uses a fixed seed (0), so an unseeded fit gives the same result every run. Also takes a `RandomStream`: each fit draws its next seed from the stream, so repeated fits differ in a reproducible sequence, and inside a search, a cross-validation function or a meta-estimator every fit draws its own seed (an integer gives every fit the same seed). IterativeImputer, the conformal classes and the causal estimators give every fit of their estimator within one of their calls the same seed, as the per-step and per-fold copies of the libraries they follow each start from a copy of the generator; a Bagging sets its members' seeds from its own (int|None|estimator, default 0).
%     optimizer_options: Extra optimizer arguments under their PyTorch names (for example ``{'betas': (0.9, 0.99), 'weight_decay': 0.01}``) (dict|None, default null).
%     nonlinearity: Activation of the recurrence, as `nn.RNN` (str, default "tanh").
%     numeric_mode: Numeric mode. None uses the library default (str|None, default null). Kernels exist for: identical, fast.
%     predict_chunk: Rows processed per chunk at prediction time (int, default 4096).
%     lr_schedule: A built-in schedule (`ConstantLR`, `WarmupLinearLR`, `WarmupCosineLR`, `StepLR`, `ExponentialLR` or `OneCycleLR`); it sets the learning rate of every optimizer step (estimator|None|int|float|bool|str|tuple|list|array|dict, default null).
%     output: 'final': one prediction per sequence, from the final state of each direction (PyTorch's h_n: a sequence's last valid step). 'sequence': one prediction a step: y holds one target (a classifier: one label of any type) a step, of shape (n_samples, n_timesteps); with lengths, the steps past a sequence's length are not read. predict then answers (n_samples, n_timesteps) and predict_proba (n_samples, n_timesteps, n_classes) (str, default "final").
%     bidirectional: Add a reverse direction to every layer, as ``nn.GRU(bidirectional=True)`` (bool, default false).
%     dropout: Dropout on the output of every layer but the last, during fit only (float, default 0.0).
%     bias: False: the recurrent layers have no biases (the head keeps its own) (bool, default true).
%     clip_grad_norm: Scale the gradients so their total 2-norm is at most this before every update, as ``torch.nn.utils.clip_grad_norm_`` (float|None, default null).
%     class_weight: Classifiers: weight of each class in the loss, ``{label: weight}`` (missing labels weigh 1) or ``'balanced'`` (``n / (n_classes * count)``) (dict|str|None, default null).
%     early_stopping: Stop when the validation loss has not improved by ``tol`` for ``n_iter_no_change`` epochs and keep the best epoch (bool, default false).
%     validation_fraction: Share of the sequences held out by ``early_stopping`` (float, default 0.1).
%     n_iter_no_change: Epochs without improvement before ``early_stopping`` stops (int, default 10).
%     tol: The improvement of the validation loss that counts for ``early_stopping`` (float, default 0.0001).
%     warm_start: Start `fit` from the fitted parameters when the shapes allow (bool, default false).
%     device: Where the model is fitted and predicts. None uses this installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU installation (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%   Methods: hidden_sequence, step, state_dict, load_state_dict
%   Fitted attributes (properties): classes_, out_activation_, n_iter_, n_timesteps_, params_, loss_curve_, validation_loss_, best_epoch_, fit_loop_, n_outputs_, n_features_in_
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        classes_  % Sorted class labels; after a fit on a label indicator (y of shape (n_samples, n_labels), 1 where the sequence has the label), its column numbers.
        out_activation_  % The function the head's outputs end in: 'softmax' over the classes, or, after a fit on a label indicator, 'logistic' for each label.
        n_iter_  % Number of optimizer steps taken.
        n_timesteps_  % Sequence length seen in `fit`.
        params_  % All parameters as one flat float32 array.
        loss_curve_  % Training loss at every optimizer step.
        validation_loss_  % With validation, the validation loss after every epoch.
        best_epoch_  % With validation, the epoch whose validation loss was lowest (the parameters restored to it).
        fit_loop_  % The number of epochs the last fit ran and the time in milliseconds its training loop took, from the start of the first epoch to the end of the last.
        n_outputs_  % Number of head outputs.
        n_features_in_  % Number of input features.
    end

    methods
        function obj = RNNClassifier(varargin)
            obj@mojolearn.Model('RNNClassifier', varargin{:});
        end

        function v = get.classes_(obj)
            v = obj.attribute('classes_');
        end

        function v = get.out_activation_(obj)
            v = obj.attribute('out_activation_');
        end

        function v = get.n_iter_(obj)
            v = obj.attribute('n_iter_');
        end

        function v = get.n_timesteps_(obj)
            v = obj.attribute('n_timesteps_');
        end

        function v = get.params_(obj)
            v = obj.attribute('params_');
        end

        function v = get.loss_curve_(obj)
            v = obj.attribute('loss_curve_');
        end

        function v = get.validation_loss_(obj)
            v = obj.attribute('validation_loss_');
        end

        function v = get.best_epoch_(obj)
            v = obj.attribute('best_epoch_');
        end

        function v = get.fit_loop_(obj)
            v = obj.attribute('fit_loop_');
        end

        function v = get.n_outputs_(obj)
            v = obj.attribute('n_outputs_');
        end

        function v = get.n_features_in_(obj)
            v = obj.attribute('n_features_in_');
        end

        function varargout = hidden_sequence(obj, varargin)
            %HIDDEN_SEQUENCE  The Python method hidden_sequence (keywords: lengths, h_0, c_0). The top recurrent layer's hidden state at every step for each sequence in X (n_samples, n_timesteps, n_features): float32 of shape (n_samples, n_timesteps, hidden_size), with the two directions side by side (2 * hidden_size) when bidirectional. Past a sequence's `lengths` entry the state repeats its last valid value. `h_0` (and `c_0` for an LSTM) set the starting state; zeros when None. Raises before fit.
            %   lengths: Each sequence's number of valid steps; past it a sequence repeats its last valid state
            %     (array|None, default null).
            %   h_0: Initial hidden state, (num_layers * num_directions, n_samples, hidden_size) (array|None, default
            %     null).
            %   c_0: Initial cell state (LSTM) (array|None, default null).
            %   Returns hidden: The top layer's hidden states h_1..h_T, (n_samples, n_timesteps, hidden_size), or (...,
            %     2 * hidden_size) when bidirectional (the forward direction first).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('hidden_sequence', varargin{:});
        end

        function varargout = step(obj, varargin)
            %STEP  The Python method step (keywords: h_0, c_0, lengths). Run the fitted network over X starting from a carried state, for streaming a sequence in pieces: pass the state a previous step returned and get the outputs for these steps and the new state. Returns (scores, (h_n, c_n)): the head's outputs for these steps (class probabilities for a classifier, the predicted values for a regressor; every step with output='sequence'), and each layer's final hidden state, shape (num_layers, n_sequences, hidden_size), with the LSTM's cell state c_n (None for GRU and RNN). A bidirectional network cannot step and raises.
            %   h_0: Initial hidden state, (num_layers * num_directions, n_samples, hidden_size) (array|None, default
            %     null).
            %   c_0: Initial cell state (LSTM) (array|None, default null).
            %   lengths: Each sequence's number of valid steps; past it a sequence repeats its last valid state
            %     (array|None, default null).
            %   Returns scores: What predict returns for regressors, or the class probabilities for classifiers, for
            %     these steps (every step with output='sequence').
            %   Returns h_n: Each layer and direction's final hidden state, (num_layers * num_directions, n_sequences,
            %     hidden_size).
            %   Returns c_n: The LSTM's final cell state (absent for GRU and RNN).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('step', varargin{:});
        end

        function varargout = state_dict(obj, varargin)
            %STATE_DICT  The Python method state_dict. The fitted parameters as a dict of float32 arrays named as PyTorch names them (the nn.LSTM, nn.GRU or nn.RNN weights such as weight_ih_l0 and bias_hh_l0, then head.weight and head.bias), in packing order, each in its own shape. Raises before fit.
            %   Returns params: One field per named parameter array (the field names are the layout's), in packing
            %     order.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('state_dict', varargin{:});
        end

        function varargout = load_state_dict(obj, varargin)
            %LOAD_STATE_DICT  The Python method load_state_dict. Replace the fitted parameters with the arrays of a dict laid out as `state_dict` returns it. Every name the network needs must be present with its shape, else KeyError or ValueError and nothing changes. Returns the estimator.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('load_state_dict', varargin{:});
        end
    end
end
