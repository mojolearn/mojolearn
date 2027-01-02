classdef LanguageModelTrainer < mojolearn.Model
%LANGUAGEMODELTRAINER  FP32 decoder language model trainer (AdamW, mean cross-entropy). The parameters and the token ids given are read on the host: the parameters go to a GPU once, when training starts, and each step sends its token ids and brings its loss back. The state stays on the device until it is read or saved (with schedule='offload' it is kept on the host).
%
%   m = mojolearn.LanguageModelTrainer(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table of numeric and logical variables (a cell of numbers is read as its numbers; a text or categorical variable is refused).
%
%   Parameters (name-value; [] is Python's None):
%     parameters: Initial parameters: one flat float32 array of shape.n_total values (the registry's tensors end to end), or a dict of named tensors as listed by parameter_registry. None draws them from random_state, which must then be given: LanguageModelTrainer(shape=shape, data_schedule=schedule, random_state=0) (array|dict|None, default null).
%     data_schedule: The JSON object describing the data (corpus, token order, batch offsets, planned steps); when it records a vocabulary its n_vocab must equal shape.vocab_size. Kept canonical; covered by a checkpoint's SHA-256 (str, required).
%     lr: AdamW learning rate (float, default 0.001).
%     betas: AdamW moment decay rates, each in [0, 1) in float32 (tuple, default [0.9, 0.999]).
%     eps: AdamW epsilon (> 0) (float, default 1e-08).
%     weight_decay: AdamW decoupled weight decay (>= 0) (float, default 0.01).
%     shape: Model dimensions (a LanguageModelConfig); None uses the defaults (estimator|None, default null).
%     resident: Keep the training state on the device between steps; None chooses the resident session (every C library column carries it) (bool|None, default null).
%     step_result: What train_step returns: 'lean' the loss, counters and flags; 'full' also the pre-update gradient. None: 'lean', or 'full' with resident=False ('lean' with resident=False is refused) (str|None, default null).
%     device: Where the trainer runs: None uses this library's device; another device is refused, naming the library that serves it (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%     random_state: Seed of the initial parameters when parameters is None: an int from 0 to 2**32 - 1. The same seed and shape give the same parameters on every device. Every weight is drawn evenly from the 256 multiples of 1/1024 from -0.125 to 0.1240234375, and the normalization weights are 1. There is no default seed: with parameters None and no random_state the trainer is refused, and so is a random_state beside parameters. Also takes a `RandomStream`: the seed is drawn from the stream when the object is made (int|None|estimator, default null).
%     devices: Train on several GPUs: the device indices, distinct and nonnegative. Each step splits its ids across logical_shards shards in row order, runs the same model kernels on whichever device holds each shard, and sums the shards' gradients in a fixed order, so the shard count and order, not the number of devices, decide the result. The training state is placed on the devices once, at the first step, and kept. One device, [d], is a placement too (unlike the estimators' devices, where [0] is the ordinary path): the training session of one replica on that device, which logical_shards above 1, schedule 'offload' and the split methods (shard_gradient, apply_gradient, the folds: a cross_vendor.Worker's trainer) need; its steps go through that session and the first read after each step copies the model back once. None trains on this library's one device (list|None, default null).
%     logical_shards: With devices: the shards of one step (1 .. 1024). train_step's ids then hold logical_shards * batch rows; shard k is rows k * batch to (k + 1) * batch. Without devices it must stay 1 (int, default 1).
%     pool_optimizer: With devices: own the AdamW moments in disjoint device ranges (schedule 'replica' only); None: True for 'replica', False otherwise. Without devices it must stay None (bool|None, default null).
%     schedule: With devices: how the model is placed: 'replica' (a resident replica per device), 'model_pool' (the decoder layers spread over the devices) or 'offload' (the state on the host, one device replaying it); fixed at construction. Without devices it must stay 'replica' (str, default "replica").
%   Methods: loss_bits, parameters_sha256, train_step, train_steps, evaluate, logits, next_bytes, export_gradients, export_state, state_dict, close, attention_stage_report, run_metadata, load_parameters, load_state_dict, save, export_checkpoint_binary, train_step_from, set_lr, shard_gradient, apply_gradient, fold_reset, shard_gradient_fold, fold_add, fold_export, optimizer_ownership, model_ownership
%   Fitted attributes (properties): shard_losses_, profile, weight_format, shape, step_, parameters_, data_schedule
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        shard_losses_  % With devices: each logical shard's loss of the last training step, in shard order (train_step's loss is their row-weighted mean). Absent without devices and before the first step.
        profile  % The name of the arithmetic profile this library's binding computes.
        weight_format  % "float32", or the packed format of the parameters given: "bfloat16", "int8", "mxfp8_e4m3", "mxfp8_e5m2" or "mxfp4_e2m1".
        shape  % The model dimensions, a LanguageModelConfig (a new state the caller owns).
        step_  % Number of completed training steps.
        parameters_  % A copy of the current flat float32 parameters (an open session downloads them).
        data_schedule  % A copy of the data_schedule descriptor (a dict), as checkpoints keep it.
    end

    methods
        function obj = LanguageModelTrainer(varargin)
            obj@mojolearn.Model('LanguageModelTrainer', varargin{:});
        end

        function v = get.shard_losses_(obj), v = obj.attribute('shard_losses_'); end
        function v = get.profile(obj), v = obj.attribute('profile'); end
        function v = get.weight_format(obj), v = obj.attribute('weight_format'); end
        function v = get.shape(obj), v = obj.attribute('shape'); end
        function v = get.step_(obj), v = obj.attribute('step_'); end
        function v = get.parameters_(obj), v = obj.attribute('parameters_'); end
        function v = get.data_schedule(obj), v = obj.attribute('data_schedule'); end
    end

    methods (Static)
        function obj = load(varargin)
            %LOAD  Restore a trainer from a JSON checkpoint written by save, to continue its training.
            obj = mojolearn.LanguageModelTrainer(mojolearn.Model.construct_named('LanguageModelTrainer.load', varargin));
        end

        function obj = from_checkpoint_binary(varargin)
            %FROM_CHECKPOINT_BINARY  Restore a trainer from export_checkpoint_binary's file (verified whole before anything is allocated).
            obj = mojolearn.LanguageModelTrainer(mojolearn.Model.construct_named('LanguageModelTrainer.from_checkpoint_binary', varargin));
        end

        function obj = from_checkpoint_bytes(varargin)
            %FROM_CHECKPOINT_BYTES  Restore a trainer from the bytes of a JSON checkpoint.
            obj = mojolearn.LanguageModelTrainer(mojolearn.Model.construct_named('LanguageModelTrainer.from_checkpoint_bytes', varargin));
        end

        function obj = for_inference(varargin)
            %FOR_INFERENCE  Make a LanguageModelTrainer that runs a trained model and holds no optimizer state: logits, next_bytes, evaluate, loss_bits and parameters_sha256 work, training methods raise. On the CPU, threaded and threads choose the threads (the threaded and single-threaded paths give the same bits); on a GPU the same calls run on the GPU, with the same bits.
            obj = mojolearn.LanguageModelTrainer(mojolearn.Model.construct_named('LanguageModelTrainer.for_inference', varargin));
        end

        function obj = for_inference_from_checkpoint(varargin)
            %FOR_INFERENCE_FROM_CHECKPOINT  Load the parameters of a JSON checkpoint written by save, with the trainer's own integrity checks, into a LanguageModelTrainer that runs the model and holds no optimizer state (as for_inference makes it).
            obj = mojolearn.LanguageModelTrainer(mojolearn.Model.construct_named('LanguageModelTrainer.for_inference_from_checkpoint', varargin));
        end
    end

    methods

        function varargout = loss_bits(obj, varargin)
            %LOSS_BITS  The Python method loss_bits. The IEEE-754 bit pattern of the float32 mean cross-entropy of the model on `ids`, of shape (batch, length + 1), as evaluate computes it: each row's first length tokens predict the next ones, the last column is only a target, and a target of -100 is left out of the mean. When every target is -100 the loss is NaN. Returned as one int64 holding the 32 bits, for comparing losses exactly. Nothing is updated.
            %   Returns bits: The float32 loss's IEEE-754 bits.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('loss_bits', varargin{:});
        end

        function varargout = parameters_sha256(obj, varargin)
            %PARAMETERS_SHA256  The Python method parameters_sha256. The SHA-256 of the model's parameters as a hex string: the digest of the flat float32 parameter vector's little-endian bytes (after any packed low-bit tensors were expanded). Takes no input.
            %   Returns sha256: SHA-256 of the parameters' little-endian float32 bytes.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('parameters_sha256', varargin{:});
        end

        function varargout = train_step(obj, varargin)
            %TRAIN_STEP  The Python method train_step. Run one training step on `ids`, an int32 array of shape (batch, length + 1) of token ids below vocab_size: each row's first length tokens predict its next ones, the mean cross-entropy is backpropagated and AdamW updates the parameters. Returns the step's loss, the completed step count (step, completed_steps and next_batch_index hold the same count), and, as step_result says, the per-tensor flags ('lean') or the pre-update gradient as one flat float32 vector ('full'). With devices, ids holds logical_shards * batch rows, shape (logical_shards * batch, length + 1): shard k is the rows k * batch to (k + 1) * batch, in row order; the step sums the shards' gradients in shard order and returns one loss, the row-weighted mean of the shard losses (each shard's loss is in shard_losses_), with step_result 'lean' and no flags. Raises TypeError for ids that are not int32 and ValueError for another shape (with devices, any row count but logical_shards * batch) or a token id outside the vocabulary.
            %   Returns loss: The step's mean cross-entropy (float32, as a float). With devices: the row-weighted mean
            %     of the shards' losses, sum(rows_k * loss_k) / sum(rows_k) in shard order; each shard's loss is in
            %     shard_losses_.
            %   Returns step: Completed steps after this one.
            %   Returns completed_steps: The same count.
            %   Returns next_batch_index: The index of the next batch (= completed_steps).
            %   Returns flags: Per-tensor flags (lean); empty with step_result='full' and with devices (state_dict holds
            %     them).
            %   Returns flat_gradients: The pre-update gradient, flat (full); empty with 'lean' and with devices
            %     (export_gradients returns the reduced gradient).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('train_step', varargin{:});
        end

        function varargout = train_steps(obj, varargin)
            %TRAIN_STEPS  The Python method train_steps. Run n_steps training steps in one call on `ids`, an int32 array of shape (n_steps, batch, length + 1), step after step as train_step would (with devices each step holds logical_shards * batch rows: shape (n_steps, logical_shards * batch, length + 1)). Returns every step's loss (float32, in order), the last step's loss and the completed step count, with the last step's flags or gradient as step_result says. Raises TypeError for ids that are not int32 and ValueError for another shape, no step, or a token id outside the vocabulary.
            %   Returns losses: One loss per step.
            %   Returns loss: The last step's loss.
            %   Returns step: Completed steps.
            %   Returns completed_steps: The same count.
            %   Returns next_batch_index: The next batch's index.
            %   Returns flags: The last step's flags (lean).
            %   Returns flat_gradients: The last step's gradient (full).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('train_steps', varargin{:});
        end

        function varargout = evaluate(obj, varargin)
            %EVALUATE  The Python method evaluate. The mean cross-entropy of the model on `ids`, an int32 array of shape (batch, length + 1) as train_step takes, returned as a float. Nothing is updated: parameters, moments and the step count stay as they were.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('evaluate', varargin{:});
        end

        function varargout = logits(obj, varargin)
            %LOGITS  The Python method logits (keywords: lengths). The model's next-token logits at every position of `ids`, an integer array of shape (batch, length) with batch from 1 to 1024 and length from 1 to the configured length: float32 of shape (batch, length, vocab_size). With lengths, row i is real at positions [0, lengths[i]) and its padding positions get +0.0. No state changes. Raises ValueError for another shape or a length outside [1, length].
            %   lengths: Ragged row lengths: row i is real at positions [0, lengths[i]); padding positions get +0.0
            %     (list|None, default null).
            %   Returns logits: Float32 logits (batch, length, vocab_size).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('logits', varargin{:});
        end

        function varargout = next_bytes(obj, varargin)
            %NEXT_BYTES  The Python method next_bytes (keywords: lengths). The greedy next token of each row of `ids` (an integer array of shape (batch, length), as logits takes): the id with the largest logit at the row's last real position (lengths[i] - 1 with lengths, else the last), ties going to the lowest id. Returns one int64 id per row. No state changes.
            %   lengths: Ragged row lengths, as for logits (list|None, default null).
            %   Returns next: One token id per row (the greedy pick, ties to the lowest id).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('next_bytes', varargin{:});
        end

        function varargout = export_gradients(obj, varargin)
            %EXPORT_GRADIENTS  The Python method export_gradients (keywords: named). The pre-update gradient of the last completed step as one flat float32 vector in parameter_registry order; with named=True it is also split into one tensor per parameter name. Takes no input.
            %   named: Also return the gradient split into named tensors (bool, default true).
            %   Returns flat_gradients: The pre-update gradient of the last completed step. With devices: the reduced
            %     gradient that step applied, the ordered sum of the shards' gradients, as one vector.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('export_gradients', varargin{:});
        end

        function varargout = export_state(obj, varargin)
            %EXPORT_STATE  The Python method export_state. The whole training state, enough to resume exactly: its metadata as canonical JSON (schema, profile, numeric_mode, registry, completed_steps, next_batch_index, config, data_schedule, model_shape) and four arrays, the flat float32 parameters, AdamW's first and second moments, and the int32 per-tensor flags. load_state_dict takes the same. Takes no input.
            %   Returns state: The state's metadata as canonical JSON (schema, profile, numeric_mode, registry,
            %     completed_steps, next_batch_index, config, data_schedule, model_shape).
            %   Returns parameters: The flat parameters.
            %   Returns m: AdamW's first moments.
            %   Returns v: AdamW's second moments.
            %   Returns flags: Per-tensor flags.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('export_state', varargin{:});
        end

        function varargout = state_dict(obj, varargin)
            %STATE_DICT  The Python method state_dict. The same as export_state: the training state's metadata as canonical JSON and its parameters, AdamW moments and per-tensor flags, which load_state_dict takes back.
            %   Returns state: The state's metadata as canonical JSON.
            %   Returns parameters: The flat parameters.
            %   Returns m: AdamW's first moments.
            %   Returns v: AdamW's second moments.
            %   Returns flags: Per-tensor flags.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('state_dict', varargin{:});
        end

        function varargout = close(obj, varargin)
            %CLOSE  The Python method close. Copy the device state (parameters, moments, counters) to the host and release the device session; the next training call opens a new session from that state. Returns the trainer.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('close', varargin{:});
        end

        function varargout = attention_stage_report(obj, varargin)
            %ATTENTION_STAGE_REPORT  The Python method attention_stage_report. The memory the open session's attention stages hold, as canonical JSON; empty (None) when no session is open. Takes no input and changes nothing.
            %   Returns report: The open session's attention stage memory as canonical JSON; empty when no session is
            %     open (Python's None).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('attention_stage_report', varargin{:});
        end

        function varargout = run_metadata(obj, varargin)
            %RUN_METADATA  The Python method run_metadata. A record of the run as canonical JSON: the training profile, the configuration, the data schedule, the library's build options, and binding_file, binding_sha256, source_sha256 and source_scope naming the loaded library file and its SHA-256. Raises RuntimeError when the library's own file cannot be located.
            %   Returns metadata: Profile, configuration, schedule and the library's build arms as canonical JSON, with
            %     binding_file, binding_sha256, source_sha256 and source_scope naming the loaded library file and its
            %     SHA-256.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('run_metadata', varargin{:});
        end

        function varargout = load_parameters(obj, varargin)
            %LOAD_PARAMETERS  The Python method load_parameters. Give a trainer made with named parameters its tensors, once, before any other call: one float32 array per tensor of parameter_registry, under its name and in its shape. A model made by for_inference also takes a bfloat16 tensor (one 2-D array of bits) or an int8 tensor (2-D int8 codes and int32 exponents, one per row), expanded exactly, or a block-scaled FP8 or FP4 tensor (the uint8 codes and scales of linalg.to_mxfp8 or linalg.to_mxfp4, both under the tensor's name, in the format the model's `element` names); all packed tensors of one model share one format. Raises ValueError when a name is missing or unknown, a shape differs or a value is not finite, and an error when the parameters were already given. Returns the trainer.
            %   Returns self: The object itself, changed in place (Python's return self).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('load_parameters', varargin{:});
        end

        function varargout = load_state_dict(obj, varargin)
            %LOAD_STATE_DICT  The Python method load_state_dict (keywords: state). Replace the training state with one export_state returned: its metadata text and its parameters, first and second moments and flags. The whole state is checked before anything changes, and any open device session is released without being exported. Raises ValueError for missing or unknown fields, another shape or a value that is not finite. Returns the trainer.
            %   parameters: Every model parameter, float32, flattened in the state's tensor order (export_state's
            %     parameters).
            %   m: AdamW's first moment of every parameter, float32, in the order of parameters.
            %   v: AdamW's second moment of every parameter, float32, in the order of parameters.
            %   flags: One int32 flag per tensor of the state, as export_state gives them.
            %   state: The state's metadata (export_state's `state` text: every field but the four arrays) (str,
            %     required).
            %   Returns self: The object itself, changed in place (Python's return self).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('load_state_dict', varargin{:});
        end

        function varargout = save(obj, varargin)
            %SAVE  The Python method save (keywords: path). Write the training state (parameters, AdamW moments, counters, configuration and schedule) to `path` as a JSON checkpoint, at most 2 MiB, replacing the file atomically; LanguageModelTrainer.load reads it back. A larger model needs export_checkpoint_binary. Returns None.
            %   path: Destination file (str, required).
            %   Returns result: Nothing (Python's None).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('save', varargin{:});
        end

        function varargout = export_checkpoint_binary(obj, varargin)
            %EXPORT_CHECKPOINT_BINARY  The Python method export_checkpoint_binary (keywords: path). Write the training state to `path` as a streamed binary checkpoint, for models of any size, replacing the file atomically; LanguageModelTrainer.from_checkpoint_binary reads it back. Returns the file's SHA-256 as a hex string.
            %   path: Destination file (str, required).
            %   Returns sha256: The file's SHA-256.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('export_checkpoint_binary', varargin{:});
        end

        function varargout = train_step_from(obj, varargin)
            %TRAIN_STEP_FROM  The Python method train_step_from (keywords: batches, steps). With devices: run one training step on batches drawn from a TokenBatches: steps gives one batch index per logical shard, in shard order; the batches are gathered once and the step runs as train_step does. Returns the step's loss (the row-weighted mean of the shard losses, which shard_losses_ then holds) and completed_steps. Raises ValueError without devices, TypeError when batches is not a TokenBatches and ValueError for a step count other than logical_shards or batches of another shape.
            %   batches: Batches whose batch and length match this trainer's (estimator, required).
            %   steps: One step index per logical shard, each at least 0 (list, required).
            %   Returns loss: The row-weighted mean of the shard losses.
            %   Returns completed_steps: The step now committed.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('train_step_from', varargin{:});
        end

        function varargout = set_lr(obj, varargin)
            %SET_LR  The Python method set_lr (keywords: lr). With devices: set the learning rate every device uses from its next update. lr is rounded to float32 and must be finite. Returns the stored float32 rate as a float. Raises ValueError without devices or for a rate that is not a finite float32.
            %   lr: The rate every device uses at its next update (admitted as float32) (float, required).
            %   Returns lr: The float32 rate stored.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('set_lr', varargin{:});
        end

        function varargout = shard_gradient(obj, varargin)
            %SHARD_GRADIENT  The Python method shard_gradient. With devices: one logical shard's loss and gradient from the current state, with no update: the building block of a cross-vendor worker, which computes its own shards and sends the gradients to the coordinator's fold. ids is the shard's int32 microbatch of shape (batch, length + 1). Returns loss (a float) and gradient (n_total float32 values, written into a given target in place). Needs devices of one device, pool_optimizer=False and schedule 'replica'; raises otherwise.
            %   ids: int32[batch, length + 1].
            %   Returns loss: The shard's loss.
            %   Returns gradient: The shard's gradient, n_total float32 values.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('shard_gradient', varargin{:});
        end

        function varargout = apply_gradient(obj, varargin)
            %APPLY_GRADIENT  The Python method apply_gradient. With devices: update the model with a folded gradient and commit the step: total is the float32 ordered fold of every logical shard's gradient, n_total values. Returns completed_steps, the step now committed. Needs the one-device 'replica' trainer of shard_gradient; raises otherwise, and ValueError for a total of another size.
            %   total: float32[n_total]: the ordered fold of every shard's gradient (cross_vendor.ordered_fold).
            %   Returns completed_steps: The step now committed.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('apply_gradient', varargin{:});
        end

        function varargout = fold_reset(obj, varargin)
            %FOLD_RESET  The Python method fold_reset. With devices: start a gradient fold on the device for the chained protocol: the fold begins from prefix (the float32 fold of the shards before this worker's block, n_total values) or empty without it. Returns None. Needs the one-device 'replica' trainer of shard_gradient.
            %   prefix: An already folded run of the shards before this worker's block; none: empty.
            %   Returns result: Nothing (Python's None).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('fold_reset', varargin{:});
        end

        function varargout = shard_gradient_fold(obj, varargin)
            %SHARD_GRADIENT_FOLD  The Python method shard_gradient_fold. With devices: compute one logical shard's gradient from the current state, as shard_gradient does, and add it to the device fold in order instead of returning it. ids is the shard's int32 microbatch of shape (batch, length + 1). Returns the shard's loss as a float. Needs the one-device 'replica' trainer of shard_gradient.
            %   ids: int32[batch, length + 1].
            %   Returns loss: The shard's loss.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('shard_gradient_fold', varargin{:});
        end

        function varargout = fold_add(obj, varargin)
            %FOLD_ADD  The Python method fold_add. With devices: add a given gradient (float32, n_total values) to the device fold, after what it holds. Returns None. Raises ValueError without a gradient or for one of another size; needs the one-device 'replica' trainer of shard_gradient.
            %   gradient: float32[n_total]: the gradient to add.
            %   Returns result: Nothing (Python's None).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('fold_add', varargin{:});
        end

        function varargout = fold_export(obj, varargin)
            %FOLD_EXPORT  The Python method fold_export (keywords: into). With devices: the device fold's total: n_total float32 values, written into a given target in place or returned. Needs the one-device 'replica' trainer of shard_gradient.
            %   into: A float32 buffer of n_total values the total is written into (array|None, default null).
            %   Returns total: The device fold's total.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('fold_export', varargin{:});
        end

        function varargout = optimizer_ownership(obj, varargin)
            %OPTIMIZER_OWNERSHIP  The Python method optimizer_ownership. With devices: which device holds which part of the optimizer state: ownership has one row per owner (the device index, then the owner's record words) and fields names the columns (in Python, a list of dicts). Raises NotImplementedError with schedule 'offload', whose optimizer state lives on the host.
            %   Returns ownership: One row per owner: the device index, then the record's words.
            %   Returns fields: The columns' names (Python's dict keys).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('optimizer_ownership', varargin{:});
        end

        function varargout = model_ownership(obj, varargin)
            %MODEL_OWNERSHIP  The Python method model_ownership. With devices: which device owns which decoder layers with schedule 'model_pool': ownership has one row per owner (the device index, then the owner's record words) and fields names the columns (in Python, a list of dicts). Raises ValueError with any other schedule.
            %   Returns ownership: One row per owner: the device index, then the record's words.
            %   Returns fields: The columns' names (Python's dict keys).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('model_ownership', varargin{:});
        end
    end
end
