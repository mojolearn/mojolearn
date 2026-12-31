% SPDX-License-Identifier: Apache-2.0
%
% Model.m: THE MATLAB ADAPTER'S RUNTIME (hand-written, generic; lane matlab-adapter, 2026-12-06).
% Every estimator class mojolearn.<Estimator> is a subclass GENERATED from capi/mojolearn_api.json
% (tools/ops/adapter_templates/matlab_template.py), and so are the data this class reads about each estimator
% (+mojolearn/+internal/ml_schema_data.m) and the core's words (+mojolearn/+internal/ml_generated.m). This file
% names no estimator, parameter, default, choice or attribute storage: the core makes each model BY NAME from named
% values (its defaults, checks, refusal texts and stages: a MATLAB error carries the core's text, its identifier
% mojolearn:<Python class word>), fits and calls it by operation, and reads its attributes by name, through the one MEX
% gateway (private/mojolearn_mex.c, compiled into +mojolearn/+internal by build_mojolearn.m). What stays here is MATLAB's
% idiom only: name-value pairs, a nested model as its state handle, text labels handed to the core as they are (the
% gateway packs them; the core encodes them and keeps classes_) and a text fit's predicted class index looked up in
% classes_, a handle object's lifetime.
%
% WHERE THE HELPERS LIVE (lane adapter-fix, 2026-12-06): the generated helpers and the MEX gateway are in the
% subpackage +mojolearn/+internal and are called by their full names (mojolearn.internal.mojolearn_mex(...),
% mojolearn.internal.ml_generated()), which MATLAB and GNU Octave both resolve. They were in +mojolearn/private, which
% MATLAB searches from a classdef method of the package and Octave 11.3 does not ("'ml_generated' undefined", every
% identity case). The data files are read once per session (ready, consts, schema_of: persistent caches); a loop that
% calls the gateway per item (get_params, grid) holds a function handle taken once before it.
%
% POSITIONS COUNT FROM 1 (Andrew, 2026-12-08: MATLAB presents 1-based indices like Julia and R): every model is made
% with the library's index base 1 ('index_base'), every function call sends "__index_base__" 1, a position parameter
% is given from 1 and sent as given (the core takes it from that base), explicit fold rows are sent with
% MOJOLEARN_VALUE_BASE1: the CORE adds or takes the 1; this adapter shifts nothing. Labels (cluster labels, class codes) are labels, not positions: as the core answers them
% (matlab/README.md).
%
% THREADS (capi/mojolearn_core.h "THREADS"): MATLAB and Octave call the gateway from their one interpreter thread, one
% call at a time, so one state is never used by two threads; the process-wide lock is the core's
% (core/process_lock.mojo); nothing here holds a lock or starts a thread.
%
% COST per public call: one or two gateway calls (the core's method words, read ONCE per (estimator, method) per
% session and cached; the outputs' size and the call), a few cell and bit operations over the call's arguments (never
% over the data), and the output's role mapping (a text classifier's predictions: one vectorised index into classes_).
classdef Model < handle

    properties (SetAccess = private)
        % The Python class name of the estimator ("KMeans").
        Estimator = ''
        % The parameters given at construction and by set_params, a 2 x n cell {name; value}.
        Params = cell(2, 0)
        % True once the model is fitted (in this session).
        IsFitted = false
    end

    properties (SetAccess = private, Transient, Hidden)
        % The core's state handle (int64; 0 once freed). Transient: a model saved to a MAT file loads with no state
        % (the core's state lives in the process that made it): save_model / load_model carry a fitted model.
        Handle = int64(0)
        Family = -1
    end

    properties (SetAccess = private, Hidden)
        % (thin4-g2, row 29: LabelForm, the MATLAB type of the fit's labels, is deleted: the core answers logical labels
        % as BOOL, which the gateway writes into a logical array)
        % lane adapt2 (nn2b2 W1, held arrays): the arrays the construction keeps (an optimizer's params), the model's
        % own single rows (never the caller's), replaced after every call by the values the core wrote; and their
        % original sizes (held_params reshapes them back)
        Held = {}
        HeldSizes = {}
    end

    properties (Constant, Hidden)
        % the operation words this runtime names (capi/mojolearn_core.h MOJOLEARN_OP_*; the ABI check at load refuses a
        % library of another layout, so they cannot drift silently)
        OP_FIT = 3
        OP_SCORE = 7
        OP_PARTIAL_FIT = 11
        OP_NAMES = 64
    end

    methods
        function obj = Model(estimator, varargin)
            % Model(estimator, name, value, ...): an unfitted model of the estimator `estimator` (its Python class
            % name) from name-value parameters; the constructor's checks run now, in the core. Use the generated
            % classes (mojolearn.KMeans('n_clusters', 3)); this form reaches every estimator the library serves.
            if nargin == 0
                return;
            end
            estimator = mojolearn.Model.text_of(estimator, 'estimator');
            if numel(varargin) == 1 && isstruct(varargin{1}) && isfield(varargin{1}, 'ml_adopt')
                % a state the core made (a clone, a loaded model file, a handle-valued attribute): adopted as it is
                a = varargin{1};
                obj.Estimator = estimator;
                obj.Handle = a.handle;
                obj.Family = a.family;
                obj.Params = a.params;
                obj.IsFitted = a.fitted;
                % (MATLAB counts from 1: the library adds the base to this state's position outputs; Andrew 2026-12-08)
                mojolearn.internal.mojolearn_mex('index_base', a.handle, 1);
                return;
            end
            mojolearn.Model.ready();
            s = mojolearn.Model.schema_of(estimator);
            data = [];
            if strcmp(s.construct_input, 'data') && mod(numel(varargin), 2) == 1
                % (the manifest's "construct_input": "data": WaveletPacket(data, ...) decomposes at once; the C form
                % takes the data as fit's X, a vector as one row. Wave 17, matlab.log WaveletPacket x9: the data is the
                % one argument before the name-value pairs (an odd count); without it the model is made unfitted, as
                % Julia's WaveletPacket(; ...) and the C construction are, and its later fit takes the data. Was: the
                % first argument always, so WaveletPacket('wavelet', 'db20') took 'wavelet' as the data and refused
                % 'db20' as no name-value pair.)
                data = varargin{1};
                varargin = varargin(2:end);
            end
            % lane adapt2 (nn2b2 W1 held arrays; lm2b GEN 3 a dict delivered by a method): such a value is no value of
            % the construction: held arrays (Python's first argument, by position or by name) are bound after it, a
            % struct of named arrays delivered after it (None at the construction)
            held = [];
            if isfield(s, 'held_param') && ~isempty(s.held_param) && ~isempty(varargin) && ...
                    ~ischar(varargin{1}) && ~mojolearn.Model.is_string(varargin{1})
                held = varargin{1};
                varargin = varargin(2:end);
            end
            if isfield(s, 'varargs_param')
                % lane w664 (the schema's varargs_param, the manifest's class-level "varargs": mojolearn.Sequential(l1,
                % l2, l3, 'numeric_mode', 'identical')): the leading arguments that are not text are that parameter's
                % items, sent as ONE value ({l1, l2, l3}: the estimator list `values_of` makes, the same C call), then
                % the name-value pairs; that name given as well is refused (one would be dropped). Once per construction;
                % the items are declarations the core copies.
                [items, names, values] = mojolearn.Model.split_args(varargin, [estimator '()']);
                if ~isempty(items)
                    if any(strcmp(names, s.varargs_param))
                        % (lane w664a: the words every language's varargs form refuses it with)
                        error('mojolearn:TypeError', ...
                              'TypeError: %s() got %s twice: as the arguments and by name; give them once', ...
                              estimator, s.varargs_param);
                    end
                    names = [{s.varargs_param}, names];
                    values = [{items}, values];
                end
            else
                [names, values] = mojolearn.Model.pairs(varargin, [estimator '()']);
            end
            if isfield(s, 'held_param') && ~isempty(s.held_param)
                k = find(strcmp(names, s.held_param), 1);
                if ~isempty(k)
                    held = values{k};
                    names(k) = [];
                    values(k) = [];
                end
            end
            % adapters3 (item 4, MATLAB row 28; core-state row 28): THE ONE-CALL CONSTRUCTION ('new_block',
            % mojolearn_estimator_new_with_block): the held arrays (the model's own single copies) under the delivering
            % method's variadic name, a dict value's named arrays under their names (the value itself the DICT naming
            % each array's element count, leftovers3 W-LO13 / wire6 W6-4) and a constructing class's data as X, all in
            % ONE call; the core delivers the block to the methods the schema names and fits on the data. (Deleted:
            % bind_held's and deliver_named's second calls and the constructing fit.)
            keys = {};
            arrays = {};
            positions = [];
            if isfield(s, 'held_param') && ~isempty(s.held_param)
                if ~iscell(held)
                    held = {held};
                end
                obj.Held = cell(1, numel(held));
                obj.HeldSizes = cell(1, numel(held));
                for k = 1:numel(held)  % driver-loop: over the held arrays (once)
                    c = zeros(1, numel(held{k}), 'single');  % (a new buffer: the core writes it, never the caller's)
                    c(:) = held{k}(:);
                    obj.Held{k} = c;
                    obj.HeldSizes{k} = size(held{k});
                    keys{end + 1} = s.held_array; %#ok<AGROW>
                    arrays{end + 1} = c; %#ok<AGROW>
                    positions(end + 1) = numel(arrays); %#ok<AGROW>
                end
            end
            sent_names = names;
            sent_values = values;
            if isfield(s, 'dict_param') && ~isempty(s.dict_param)
                k = find(strcmp(names, s.dict_param), 1);
                if ~isempty(k) && isstruct(values{k})
                    delivered = values{k};
                    fields = fieldnames(delivered);
                    for j = 1:numel(fields)  % driver-loop: over the named arrays (once)
                        keys{end + 1} = fields{j}; %#ok<AGROW>
                        arrays{end + 1} = delivered.(fields{j}); %#ok<AGROW>
                    end
                    % (thin6-g2b, as Julia's `_delivered` since adapters-thin K7 row 35: the dict's arrays go AS GIVEN,
                    % the named block, and the value is not sent at the construction; the core counts and delivers
                    % them. Deleted: the struct of element counts sent as the value.)
                    sent_names(k) = [];
                    sent_values(k) = [];
                end
            end
            x = [];
            if strcmp(s.construct_input, 'data')
                x = data;
                if isvector(data) && ~isstruct(data)
                    % (lane thin8-g2, capi-root2 thin7 FOR 6: a vector of data is Python's 1-D data, the gateway's
                    % rank-1 descriptor, and the core reads a construction's rank-1 data as ONE row. Deleted: the
                    % 1 x n reshape that decided it here.)
                    x = mojolearn.Model.shaped(data, numel(data));
                end
            end
            obj.Estimator = estimator;
            obj.Params = [names; values];
            [obj.Handle, obj.Family, left] = mojolearn.Model.construct(estimator, s, sent_names, sent_values, keys, ...
                                                                       arrays, x, positions);
            % lane leftovers-b (Andrew, 2026-12-08: MATLAB presents 1-based indices like Julia and R): the library adds
            % the base to this state's position outputs (attributes, method outputs, get_params); nothing shifts here
            mojolearn.internal.mojolearn_mex('index_base', obj.Handle, 1);
            if ~isempty(positions)
                obj.Held = left;  % (the held arrays as the core left them)
            end
            if ~isempty(x)
                obj.IsFitted = true;  % (a class that fits on its data is fitted by the construction)
            end
        end

        function delete(obj)
            % Frees the core's state, exactly once (here, or when the last reference goes).
            if obj.Handle ~= 0
                h = obj.Handle;
                obj.Handle = int64(0);
                mojolearn.internal.mojolearn_mex('free', h, obj.Family);
            end
        end

        % ---- the verbs every model has (the core refuses a method the estimator does not have, in Python's
        % AttributeError words); the generated classes add the estimator's other methods

        function obj = fit(obj, varargin)
            % m.fit(X, y, 'sample_weight', w, 'keyword', value, ...): fits the model in place and returns it. X is a
            % numeric or logical matrix (rows = samples), a sparse matrix, or rows x steps x features; y the targets or
            % a classifier's labels (numbers, logical, a cell of texts, a string or categorical array). The fit
            % method's keywords by name, checked by the core.
            out = obj.apply_method('fit', varargin{:});
            if ~isa(out, 'mojolearn.Model')
                obj = out;  % (a fit returning Python's result object: the manifest's "result_object")
            end
        end

        function obj = partial_fit(obj, varargin)
            % m.partial_fit(X, y, 'classes', labels, ...): one more batch over the model's state, in place.
            obj.apply_method('partial_fit', varargin{:});
        end

        function out = predict(obj, varargin)
            % m.predict(X, ...): the fitted model's predictions (a text classifier's: a column cell of its classes).
            out = obj.apply_method('predict', varargin{:});
        end

        function out = transform(obj, varargin)
            % m.transform(X, ...); a label transformer: m.transform(labels).
            out = obj.apply_method('transform', varargin{:});
        end

        function out = inverse_transform(obj, varargin)
            % m.inverse_transform(X, ...)
            out = obj.apply_method('inverse_transform', varargin{:});
        end

        function out = predict_proba(obj, varargin)
            % m.predict_proba(X): one column per class, in classes_ order.
            out = obj.apply_method('predict_proba', varargin{:});
        end

        function out = score(obj, varargin)
            % m.score(X, y, 'sample_weight', w): the estimator's default score.
            out = obj.apply_method('score', varargin{:});
        end

        function out = fit_predict(obj, varargin)
            % m.fit_predict(X, y, ...): fits in place and returns the training rows' output.
            out = obj.apply_method('fit_predict', varargin{:});
        end

        function out = fit_transform(obj, varargin)
            % m.fit_transform(X, y, ...): fits in place and returns the transformed training rows.
            out = obj.apply_method('fit_transform', varargin{:});
        end

        function varargout = apply_method(obj, method, varargin)
            % [out1, out2, ...] = m.apply_method(method, X, y, 'keyword', value, ...): any method of the estimator by
            % its Python name (the generated methods call this). Leading arguments that are not text are positional:
            % the method's positional inputs (X, y, ...) then Python's positional keywords, in Python's order; the
            % rest are name-value pairs. Several outputs come back in Python's tuple order.
            % (lane matlab-mojo, the names rule: was `apply`, the name of the trees' own core method apply (the leaf
            % indices), which the generated classes left out; the runtime's helper is renamed, the core's keeps its name)
            method = mojolearn.Model.text_of(method, 'method');
            s = obj.schema();
            mi = mojolearn.Model.method_schema(s, method);
            core = mojolearn.Model.core_method(obj.Estimator, method);
            if core(1) == mojolearn.Model.OP_FIT || core(1) == mojolearn.Model.OP_PARTIAL_FIT
                try
                    [varargout{1:max(nargout, 1)}] = obj.apply_plain(method, core, mi, varargin);
                catch refusal
                    % a refused fit: the warnings its members gave before the refusal, then the refusal, as in Python
                    if ~isempty(obj.Handle) && obj.Handle ~= 0
                        [texts, cats] = mojolearn.internal.mojolearn_mex('refused_notices', obj.Handle, obj.Family);
                        mojolearn.internal.ml_warn(texts, cats);
                    end
                    rethrow(refusal);
                end
            else
                [varargout{1:max(nargout, 1)}] = obj.apply_plain(method, core, mi, varargin);
            end
            % (thin6-g2: a method's one output container (Session.shape, learning_rates) arrives NESTED from the core,
            % member_result_container, and is read by the one nested reader, result_value -> read_result; the
            % `mi.container` wrap by `contain` is deleted)
            % (lane adapters-thin K2: `split_outputs`, the counts read after the call and the column cut, deleted: THE
            % LIST FORM is the core's, read nested by call_method / call_named / fit_method)
        end

        function varargout = session_function(obj, path, args, model)
            % lanes w885, w897: a function or a class of the library in an ops Session, by the path its reference gives it
            % (what s.signal.find_peaks(x, 'height', 0.5) and s.PCA('n_components', 3) call: SessionFunctions.m), or a
            % member of the class of model, an estimator of the session (SessionEstimator.m). args as every function of the
            % package takes them: the leading arguments that are not text by position, then name-value pairs; an array among
            % them is an entry of the call's array block. The core binds them. Several outputs come back in the reference's
            % order; a call that answers nothing but the estimator (fit) answers it.
            [args, names, values] = mojolearn.Model.split_args(args, [path '()']);
            named = struct();
            if ~isempty(names)
                named = containers.Map(names, values, 'UniformValues', false);
            end
            if nargin > 3
                args = cellfun(@mojolearn.Model.table_columns, args(:).', 'UniformOutput', false);
                args = [{model.session_tensor()}, args];
                if ~isempty(names)
                    named = containers.Map(names, cellfun(@mojolearn.Model.table_columns, values(:).', 'UniformOutput', ...
                        false), 'UniformValues', false);
                end
            end
            [args, block] = mojolearn.Model.function_args(args, {});
            [named, block] = mojolearn.Model.function_args(named, block);
            [tensors, names, ~, classes, state] = obj.apply_method('function', 'function', path, 'positional', ...
                struct('ml_tree', {args}), 'arguments', struct('ml_tree', {named}), 'arrays', block);
            names = reshape(cellstr(names), 1, []);
            classes = reshape(cellstr(classes), 1, []);
            if state > 0  % (the place of the tensor that is the estimator from here on, from 1)
                model.session_tensor(tensors{state});
                tensors(state) = [];
                names(state) = [];
                classes(state) = [];
                if isempty(names)
                    varargout = {model};
                    return;
                end
            end
            for k = find(~cellfun(@isempty, classes))  % small-loop(one answer's tensors)
                tensors{k} = mojolearn.SessionEstimator(obj, classes{k}, tensors{k});
            end
            for k = find(~cellfun(@isempty, regexp(names, '\.@texts$', 'once')))
                % (it stands for texts, which the session's function_value of it answers)
                tensors{k} = obj.apply_method('function_value', 'function_value', tensors{k});
                names{k} = names{k}(1:end - 7);
            end
            whole = regexprep(names, '\..*$', '');
            out = {};
            k = 1;
            while k <= numel(whole)  % driver-loop: over one answer's tensors (a handful), one output's parts together
                last = k;
                while last < numel(whole) && strcmp(whole{last + 1}, whole{k})
                    last = last + 1;
                end
                out{end + 1} = mojolearn.Model.answer_part(names(k:last), tensors(k:last), whole{k}); %#ok<AGROW>
                k = last + 1;
            end
            varargout = out(1:min(max(nargout, 1), numel(out)));
        end

        % ---- attributes, parameters, copies, files

        function v = attribute(obj, name)
            % m.attribute(name): the fitted attribute of the Python estimator of that name ('coef_',
            % 'cluster_centers_', ...); the generated classes also read each as a property (m.coef_). The core says
            % where it is stored and refuses an unknown name. A list attribute is a column cell of its items; a
            % text attribute a column cell of texts; an attribute holding fitted estimators a model (or a column cell
            % of models) that owns its own state; Python's None [].
            name = mojolearn.Model.text_of(name, 'attribute');
            v = obj.attribute_plain(name, obj.schema());  % (the schema found once per read, as before)
            % (lane adapters-thin K4: a container attribute arrives nested from the core, attribute_plain; the per-
            % attribute container specs and `contain`'s CSR / rows / dict forms for attributes are deleted. Lane
            % adopt-r-matlab, core-forms B1: a keyed STATE attribute (SurvivalX fitters_ by causes_) is the core's
            % named states, `present_models`; deleted: `keyed_map`'s second read here)
        end

        function obj = set_attribute(obj, name, value)
            % m.set_attribute(name, value): assigns the fitted attribute of the Python estimator of that name
            % (IncrementalPCA's 'components_', KernelPCA's 'eigenvectors_', ...); the next call uses it. value is a
            % real numeric vector or matrix of the attribute's shape. Only an attribute the estimator allows to be
            % assigned is taken; any other, a wrong shape or a wrong type is refused in the core's words.
            % (lane thin9-g2, api-fix "FOR THE LANGUAGE LANES": one gateway call, the core decides)
            name = mojolearn.Model.text_of(name, 'attribute');
            mojolearn.internal.mojolearn_mex('set_attribute', obj.live(), obj.Estimator, name, value);
        end

        function v = get_params(obj, key)
            % m.get_params(): every parameter as the core holds it (as given, else the core's default), a struct;
            % m.get_params(name): one of them. An integer parameter whose definition bounds it to 32 bits (a count:
            % n_clusters, max_iter) is an int32, any other its exact value, an int64.
            h = obj.live();
            if nargin >= 2
                key = mojolearn.Model.text_of(key, 'key');
                v = mojolearn.Model.int_answer(obj.param_value(mojolearn.internal.mojolearn_mex('get_param', h, key)), key);
                return;
            end
            % lane adopt-r-matlab (core-forms B4): every parameter WHOLE, ONE core call (the gateway's 'get_params',
            % mojolearn_estimator_get_params), read as a mapping by the one nested reader (one parameter too), each
            % value in MATLAB's form (`answer_value`: a nested estimator the model given). (Deleted: one 'get_param' per
            % name of the schema's param_names.)
            r = mojolearn.internal.mojolearn_mex('get_params', h, 0);
            r.ml_form(1) = 1;  % (MOJOLEARN_RESULT_FORM_FIELDS: a mapping by name, of one parameter too)
            v = mojolearn.Model.read_result(r.names, r.values, r);
            if ~isstruct(v)
                v = struct();
            end
            f = fieldnames(v);
            for k = 1:numel(f)  % driver-loop: over the parameters (once per get_params)
                v.(f{k}) = mojolearn.Model.int_answer(obj.answer_value(v.(f{k})), f{k});
            end
        end

        function obj = set_params(obj, varargin)
            % m.set_params(name, value, ...): scikit-learn's set_params, in place (a fitted model keeps its fit where
            % the new values allow it; else the core refuses in words and the model is left as it was).
            h = obj.live();
            s = obj.schema();
            [names, values] = mojolearn.Model.pairs(varargin, 'set_params()');
            % (lane adopt-r-matlab, core-forms B5: no value type sent: the core reads each value by its parameter's type;
            % a param_grid tagged 'tree' as the construction tags it)
            types = mojolearn.Model.tree_types(names, s);
            core_values = cellfun(@(v) mojolearn.Model.core_value(v), values, 'UniformOutput', false);
            mojolearn.internal.mojolearn_mex('set_params', h, names, core_values, types);
            for k = 1:numel(names)
                j = find(strcmp(obj.Params(1, :), names{k}), 1);
                if isempty(j)
                    obj.Params(:, end + 1) = {names{k}; values{k}};
                else
                    obj.Params{2, j} = values{k};
                end
            end
        end

        function m = clone(obj)
            % m.clone(): scikit-learn's clone, a NEW unfitted model with the same parameters (the core's clone).
            [h, f] = mojolearn.internal.mojolearn_mex('clone', obj.live());
            m = mojolearn.Model.adopt(h, f, obj.Estimator, false, obj.Params);
        end

        function bytes = save_model(obj, file)
            % bytes = m.save_model() or m.save_model(file): the bytes of the model file the Python package's save
            % writes (it loads in Python, in every language of the core and with mojolearn.Model.load_model).
            bytes = mojolearn.internal.mojolearn_mex('model_save', obj.live(), obj.Family);
            if nargin >= 2
                fid = fopen(mojolearn.Model.text_of(file, 'file'), 'w');
                if fid < 0
                    error('mojolearn:adapter', 'cannot open %s for writing', file);
                end
                closer = onCleanup(@() fclose(fid));
                fwrite(fid, bytes, 'uint8');
            end
        end

        function saved = to_saved_state(obj)
            % saved = m.to_saved_state(): the state as the core's ONE blob (ABI 14, core-state row 15:
            % mojolearn_state_save, fitted or not) in a struct a MAT file holds, for mojolearn.Model.restore_state.
            % (lane matlab-mojo, the names rule: was `save_state`, the name of Session's own core method; renamed as
            % the Rust and Go runtimes' helper is)
            saved = struct();
            saved.estimator = obj.Estimator;
            saved.params = obj.Params;
            saved.fitted = obj.IsFitted;
            saved.blob = mojolearn.internal.mojolearn_mex('state_save', obj.live(), obj.Family);
        end

        function d = fitted_digest(obj)
            % 64 lowercase hex digits over the fitted state (the core's digest_: in identical mode the same fit gives
            % the same digest on the CPU and on every GPU).
            d = mojolearn.internal.mojolearn_mex('digest', obj.live(), obj.Family, 0);
        end

        function d = training_digest(obj)
            % 64 lowercase hex digits over how the model was trained (iteration counts, losses, convergence).
            d = mojolearn.internal.mojolearn_mex('digest', obj.live(), obj.Family, 1);
        end

        function m = runtime_numeric_mode(obj)
            % 'identical' or 'fast': the mode of the core library the model runs on. (lane matlab-mojo, the names rule:
            % was `numeric_mode_used`, the name of CausalLM's own core method; renamed as the Rust and Go runtimes' is)
            u = mojolearn.internal.mojolearn_mex('used', obj.live(), obj.Family);
            m = u.numeric_mode;
        end

        function v = runtime_vendor(obj)
            % 'cpu', 'metal', 'cuda' or 'hip'. (lane matlab-mojo: was `vendor_used`, CausalLM's own core method's name)
            u = mojolearn.internal.mojolearn_mex('used', obj.live(), obj.Family);
            v = u.vendor;
        end

        function p = held_params(obj)
            % m.held_params(): the arrays an optimizer keeps (made with them: mojolearn.SGD({w, b}, 'lr', 0.1)), as its
            % steps left them, each single in its original size (a cell); {} for any other model. (lane adapt2)
            p = cell(1, numel(obj.Held));
            for k = 1:numel(obj.Held)
                p{k} = reshape(obj.Held{k}, obj.HeldSizes{k});
            end
        end

        function tf = is_live(obj)
            % false for a deleted model and for one loaded from a MAT file (its core state is not saved there).
            tf = obj.Handle ~= 0;
        end

        function disp(obj)
            state = 'unfitted';
            if obj.Handle == 0
                state = 'no native state';
            elseif obj.IsFitted
                state = 'fitted';
            end
            fprintf('  mojolearn %s (%s)', obj.Estimator, state);
            for k = 1:size(obj.Params, 2)
                fprintf(' %s=%s', obj.Params{1, k}, mojolearn.Model.show(obj.Params{2, k}));
            end
            fprintf('\n');
        end
    end

    methods (Static)
        function use(target, mode)
            % mojolearn.Model.use(target, mode): the core library this session loads, before its first model:
            % target 'cpu' (libmojolearn_core, the CPU column; it answers mode 'fast' with its identical kernels) or a
            % GPU column 'metal' / 'sm_80' / 'sm_89' / 'gfx942', mode 'identical' (default) or 'fast' ('sm_89' is
            % identical only: 'sm_80' with 'fast' is the fast library of every NVIDIA GPU)
            % (libmojolearn_core_<target>_<mode>); or one argument, the library's name. The environment's
            % MOJOLEARN_LIB_NAME chooses it the same way. A session loads one library.
            target = mojolearn.Model.text_of(target, 'target');
            if nargin < 2
                mode = 'identical';
            end
            mode = mojolearn.Model.text_of(mode, 'mode');
            if strncmp(target, 'mojolearn_core', 14)
                name = target;
            elseif strcmp(target, 'cpu')
                name = 'mojolearn_core';
            else
                name = sprintf('mojolearn_core_%s_%s', target, mode);
            end
            mojolearn.internal.mojolearn_mex('use', name);
        end

        function c = column()
            % The loaded library's column: struct device ('cpu' / 'gpu'), vendor, numeric_mode, library, path.
            mojolearn.Model.ready();
            c = mojolearn.internal.mojolearn_mex('column');
        end

        function v = version()
            % The Mojolearn version the loaded library was generated with.
            mojolearn.Model.ready();
            v = mojolearn.internal.mojolearn_mex('version');
        end

        function s = error_details()
            % What the last refusal of the core is, for a program: a struct with error, the stable identifier
            % ('INVALID_ARGUMENT', 'NOT_FITTED', ...), operation, argument, reason, supported and see, '' where it states
            % none; [] when nothing was refused. In MATLAB a caught error has them too (err.Code, err.Fields); GNU Octave
            % reads them here, in the catch, before another call.
            mojolearn.Model.ready();
            s = mojolearn.internal.mojolearn_mex('details');
        end

        function s = notice_details(text, operation)
            % What a warning is, for a program: the same struct for a warning's words, as lastwarn gives them (error is
            % 'NOT_CONVERGED' for a fit that stopped early, '' for a warning about none of the identifiers' conditions).
            % operation (optional) is what was called ('Lasso').
            if nargin < 2
                operation = '';
            end
            mojolearn.Model.ready();
            s = mojolearn.internal.mojolearn_mex('details', text, operation);
        end

        function [names, values] = verify_fields(coverage, flags, lane)
            % ABI 12 (lane CORE-VERIFY): THE CORE VERIFY's RESULT as two cell rows (field names, field values):
            % mojolearn_verify_run over lane `lane` (the generated verify.m's: the manifest's verify_all, or what
            % verify_lane answered) with flags (coverage false) or mojolearn_verify_coverage (true).
            % +mojolearn/verify.m and verify_coverage.m (generated from the manifest) make the table. The core holds its
            % process-wide lock for the whole run (core/process_lock.mojo).
            % (`lane` optional: the two-argument call of before runs every lane, so no existing caller breaks)
            if nargin < 3
                lane = -1;
            end
            mojolearn.Model.ready();
            [names, values] = mojolearn.internal.mojolearn_mex('verify', logical(coverage), double(flags), double(lane));
        end

        function lane = verify_lane(test)
            % The lane of the verify test named `test` (mojolearn_verify_find: an unknown name is refused in the
            % core's words). Once per verify call that names a test.
            mojolearn.Model.ready();
            lane = mojolearn.internal.mojolearn_mex('verify_lane', test);
        end

        function m = load_model(src, estimator, device)
            % mojolearn.Model.load_model(file_or_bytes, estimator, device): a fitted model from a model file (a path,
            % or its bytes as uint8), as Python's Class.load(path); estimator: its class name or a model of it; device
            % (optional): [] the loaded library's own column, 'gpu' or 'cpu' (the core's device word; any other value
            % refused in the core's words).
            mojolearn.Model.ready();
            if isa(estimator, 'mojolearn.Model')
                estimator = estimator.Estimator;
            end
            if nargin < 3
                device = [];
            elseif isstring(device) && isscalar(device)
                device = char(device);
            end
            estimator = mojolearn.Model.text_of(estimator, 'estimator');
            [h, f] = mojolearn.internal.mojolearn_mex('model_load', mojolearn.Model.file_bytes(src), estimator, ...
                                                      device);
            m = mojolearn.Model.adopt(h, f, estimator, true, cell(2, 0));  % (its labels are the core's: ABI 14)
            % ABI 15 (header: "an adapter reads them once after the load"): the load's warnings (a .npy header's
            % invalid escape: DeprecationWarning), raised once, as Python raises them at load
            m.warn_notices();
        end

        function t = model_format(src)
            % The format tag of a model file ('mojolearn-kmeans-1', ...), without loading it.
            mojolearn.Model.ready();
            t = mojolearn.internal.mojolearn_mex('model_format', mojolearn.Model.file_bytes(src));
        end

        function m = restore_state(saved)
            % The model mojolearn.Model.to_saved_state's blob holds (mojolearn_state_load: another class or another library
            % build is refused in the core's words); its labels are the core's (ABI 14).
            mojolearn.Model.ready();
            [h, f] = mojolearn.internal.mojolearn_mex('state_load', saved.blob, saved.estimator);
            m = mojolearn.Model.adopt(h, f, saved.estimator, saved.fitted, saved.params);
        end

        function v = as_float(x)
            % mojolearn.Model.as_float(x): the number x sent as Python's float whatever its parameter's type. A
            % double is sent by its parameter's type: a float where the parameter takes no int (tol = 10 is 10.0); an
            % int where it takes an int and no float (n_clusters = 3 is 3); where it takes both (max_features), a
            % whole number above 1 in magnitude is an int (3 features) and 0, 1 or -1 a float (1 is 1.0, all of them,
            % as a fraction is at most 1). as_float(x) sends 2.0 where 2 would be an int; an integer class (int64(1))
            % is always an int (one feature).
            v = struct('ml_float', double(x));
        end

        function a = shaped(data, shape)
            % mojolearn.Model.shaped(data, shape): an array of a stated shape (its logical extents, Python's shape),
            % where MATLAB's own size does not say it, as a function array or as a parameter value: a vector of rank
            % 1 vs a one-column or one-row matrix ([1 3]: a 1 x 3 matrix, which MATLAB holds as a row vector), a
            % list of one element ([1]: Python's [5], which MATLAB holds as the number 5), a scalar of rank 0. data is
            % a MATLAB array of that many elements, in MATLAB's order (reshape(data, shape) is the array meant). As X,
            % shaped(x, [n]) is Python's 1-D X: the library reads it in the method's vector form (one row or one
            % column) and refuses it, in its words, for a method that takes none.
            a = struct('mojolearn_shaped', true, 'data', {data}, 'shape', double(shape(:)'));
        end

        function v = check_result_object(cls, varargin)
            % mojolearn.Model.check_result_object(class_name, Name, Value, ...): Python's check(result) for a result
            % object of that class (estimator None, result_class the class: the core answers why nothing is compared;
            % genfix3 G3-3, lane adapters2). Returns check's report, as mojolearn.check does.
            v = mojolearn.check([], [], 'result_class', mojolearn.Model.text_of(cls, 'class_name'), varargin{:});
        end

        function varargout = call_function(path, spec, varargin)
            % The generated function files call this: ONE CALL of the core's public function at `path` (found once
            % per session), its arrays and values from the arguments (leading arguments that are not text are
            % positional, in Python's order; the rest name-value pairs), its outputs in the manifest's order (one
            % asked of several unnamed outputs: a struct of them by name).
            [onames, outs] = mojolearn.Model.call_function_all(path, spec, varargin{:});
            order = spec.output_names;
            if isempty(order)
                order = onames;
            end
            varargout = cell(1, max(nargout, 1));
            for k = 1:max(nargout, 1)
                if k <= numel(order)
                    j = find(strcmp(onames, order{k}), 1);
                    if ~isempty(j)
                        varargout{k} = outs{j};
                    end
                end
            end
            if nargout <= 1 && numel(onames) > 1 && isempty(spec.output_names)
                varargout{1} = mojolearn.Model.fields_struct(onames, outs);
            end
        end

        function [onames, outs] = call_function_all(path, spec, varargin)
            % Every visible output of one function call by name (two cell rows, the core's names and order): what
            % call_function orders, and what the conformance replay reads by name.
            mojolearn.Model.ready();
            persistent ids;
            if isempty(ids)
                ids = containers.Map('KeyType', 'char', 'ValueType', 'double');
            end
            if isKey(ids, path)
                id = ids(path);
            else
                id = mojolearn.internal.mojolearn_mex('function_find', path);
                ids(path) = id;
            end
            [pos, names, values] = mojolearn.Model.split_args(varargin, [path '()']);
            goes = mojolearn.Model.beside_objects([pos, values]);
            pos = cellfun(@mojolearn.Model.given_object, pos, 'UniformOutput', false);
            values = cellfun(@mojolearn.Model.given_object, values, 'UniformOutput', false);
            if numel(pos) > numel(spec.positional)
                error('mojolearn:TypeError', '%s() takes %d positional arguments but %d were given', path, ...
                      numel(spec.positional), numel(pos));
            end
            names = [spec.positional(1:numel(pos)), names];
            values = [pos, values];
            for k = 1:size(goes, 1)  % small-loop(what goes with the call's objects; one the call gives itself stands)
                if ~any(strcmp(names, goes{k, 1}))
                    names{end + 1} = goes{k, 1}; %#ok<AGROW>
                    values{end + 1} = goes{k, 2}; %#ok<AGROW>
                end
            end
            if isfield(spec, 'frame')  % lane w818 (compose.column_selection alone)
                [names, values] = mojolearn.Model.frame_given(names, values, spec.frame);
            end
            akeys = {};
            arrays = {};
            ranks = [];
            vkeys = {};
            vvals = {};
            for k = 1:numel(names)
                j = find(strcmp(spec.array_names, names{k}), 1);
                if isempty(j) && any(names{k} == '.')
                    % "<list>.<name>": one item of a named ARRAY LIST given by its key
                    j = find(strcmp(spec.array_names, strtok(names{k}, '.')) & spec.array_named, 1);
                    if ~isempty(j)
                        akeys{end + 1} = names{k}; %#ok<AGROW>
                        arrays{end + 1} = mojolearn.Model.array_value(values{k}); %#ok<AGROW>
                        ranks(end + 1) = spec.array_ranks(j); %#ok<AGROW>
                        continue;
                    end
                end
                if isempty(j) && isfield(spec, 'part_names')
                    % (wave 17, matlab.log simulate's term_shapes x3, matmul_int15's a_lo: a C-only PART of a whole
                    % argument ("part_of") given by its own name is that array, in its part's rank, as the record form
                    % gives it; it went among the named values and the core refused it, "an array argument; pass it
                    % among the arrays")
                    p = find(strcmp(spec.part_names, names{k}), 1);
                    if ~isempty(p)
                        akeys{end + 1} = names{k}; %#ok<AGROW>
                        arrays{end + 1} = mojolearn.Model.array_value(values{k}); %#ok<AGROW>
                        ranks(end + 1) = spec.part_ranks(p); %#ok<AGROW>
                        continue;
                    end
                end
                if isempty(j)
                    vkeys{end + 1} = names{k}; %#ok<AGROW>
                    vvals{end + 1} = values{k}; %#ok<AGROW>
                    continue;
                end
                v = values{k};
                if isfield(spec, 'part_names') && isstruct(v) && isscalar(v) && ~isfield(v, 'mojolearn_shaped') && ...
                        any(strcmp(spec.part_of, names{k}))
                    % lane forms-b (parity-large-a W-b, the manifest's "part_of"): a whole argument given as a RECORD
                    % (read_smiles' result: a struct of its fields) is sent as its C-only parts, each field of a part's
                    % name an array of its own, the whole left out (Python's None); layout only
                    for p = find(strcmp(spec.part_of, names{k}))  % driver-loop: over the record's parts
                        part = spec.part_names{p};
                        if isfield(v, part) && ~isequal(v.(part), [])
                            akeys{end + 1} = part; %#ok<AGROW>
                            arrays{end + 1} = mojolearn.Model.array_value(v.(part)); %#ok<AGROW>
                            ranks(end + 1) = spec.part_ranks(p); %#ok<AGROW>
                        end
                    end
                    continue;
                end
                if spec.array_lists(j) && iscell(v) && ~iscellstr(v)
                    % an ARRAY LIST: the key once per item, in order
                    for i = 1:numel(v)
                        akeys{end + 1} = names{k}; %#ok<AGROW>
                        arrays{end + 1} = mojolearn.Model.array_value(v{i}); %#ok<AGROW>
                        ranks(end + 1) = spec.array_ranks(j); %#ok<AGROW>
                    end
                elseif spec.array_named(j) && isstruct(v) && ~isfield(v, 'mojolearn_shaped')
                    % a named ARRAY LIST: each item keyed "<list>.<name>"
                    f = fieldnames(v);
                    for i = 1:numel(f)
                        akeys{end + 1} = [names{k} '.' f{i}]; %#ok<AGROW>
                        arrays{end + 1} = mojolearn.Model.array_value(v.(f{i})); %#ok<AGROW>
                        ranks(end + 1) = spec.array_ranks(j); %#ok<AGROW>
                    end
                else
                    akeys{end + 1} = names{k}; %#ok<AGROW>
                    arrays{end + 1} = mojolearn.Model.array_value(v); %#ok<AGROW>
                    ranks(end + 1) = spec.array_ranks(j); %#ok<AGROW>
                end
            end
            % (lane adopt-r-matlab, core-forms B5: no value type sent: the core reads each value by its parameter's type)
            vtypes = repmat({''}, 1, numel(vkeys));
            vvals = cellfun(@(v) mojolearn.Model.core_value(v), vvals, 'UniformOutput', false);
            % lane leftovers-b (Andrew, 2026-12-08: MATLAB counts from 1): the library writes this call's position
            % outputs from 1 (the reserved value "__index_base__", as Julia and R send it); nothing shifts here
            vkeys{end + 1} = '__index_base__';
            vvals{end + 1} = int64(1);
            vtypes{end + 1} = 'int';
            % (lane adapters-thin K3: the whole RESULT rides as a 5th output, `formed`, read by the one nested reader for
            % the outputs the core answers nested)
            % (thin3-g2, thin2-core row 18: no 'follows' pairs: the gateway asks the core the followed dtypes)
            % (Deleted, lane w630a: the 'by_key' outputs, genfix4 G4-1's one RESULT field per key, whose one output was
            % read_h5ad's elements; read_h5ad answers a SingleCellData now, task L7)
            % lane w682b: an array the core WRITES (the schema's "inplace": nn.init's tensor, clip_grad_norm_'s grads)
            % goes as a FRESH array, never the caller's (a MEX input is read-only and copy-on-write: its data may be
            % shared with every variable assigned from it); only a function whose spec names one pays the field test
            written = false(1, numel(arrays));
            if isfield(spec, 'inplace')
                [arrays, written] = mojolearn.Model.fresh_arrays(akeys, arrays, spec);
            end
            [onames, outs, nt, nc, formed] = mojolearn.internal.mojolearn_mex('function_call', id, vkeys, vvals, ...
                                                                vtypes, akeys, arrays, ranks);
            % (wave 2, the reader rule of the Go, Rust, C++ and Lean adapters) an output the RESULT keeps only as dotted
            % fields and no field of its own name (a CSR output's .indptr / .indices / .data / .shape: neighbors_graph's
            % distances, shared_neighbors_graph's graph) is nested too, whether or not the manifest lists it: it was
            % answered [] ('no output named distances.indptr'). Decided from the names the gateway answered, once per
            % call, no core call.
            nested = {};
            if isfield(spec, 'nested_names'), nested = spec.nested_names; end
            if isstruct(formed) && isfield(formed, 'names') && ~isempty(formed.names)
                heads = strtok(formed.names, '.');
                nested = [nested, onames(cellfun(@isempty, outs) & ismember(onames, heads))];
            end
            if ~isempty(nested) && isstruct(formed)
                % the outputs the core answers NESTED (a cut "<out>.<j>", a list "<out>.<i>"), each by its name from the
                % one nested reading of the RESULT; nothing is cut or parsed here
                % (thin-g2 audit: read_result, not formed_value: a RESULT whose one top-level field is the nested
                % output, the others in their dsts, would be unwrapped to that list by list_or_value and lost here)
                tree = mojolearn.Model.read_result(formed.names, formed.values, formed);
                for k = find(ismember(onames, nested))
                    % (wave 27, as R's ml_result_list_of fix: a nested output the core answers as ONE field of its own
                    % name, named by an "@nesting" path with no dotted children (trim_propensity's band holding both
                    % values), is not in the 5th output, which holds the dotted fields only (mojolearn_mex.c
                    % ml_formed_dir): the tree made that path's items empty and the field read above was replaced by
                    % them. The tree is read only for an output with dotted fields; else the field read above stays)
                    if ~isempty(outs{k}) && ~any(strncmp(formed.names, [onames{k} '.'], numel(onames{k}) + 1))
                        continue;
                    end
                    if isstruct(tree) && isfield(tree, onames{k})
                        outs{k} = tree.(onames{k});
                        if iscell(outs{k})
                            % (thin-g2 audit: the items in a COLUMN cell, as `split_outputs` cut them at ff270fa293)
                            outs{k} = outs{k}(:);
                        end
                    end
                end
            end
            % new states adopted FIRST, then the warnings (a warning the caller made an error must not leave states
            % nothing owns; audit-matlab)
            outs = cellfun(@(v) mojolearn.Model.adopt_field(v), outs, 'UniformOutput', false);
            % (thin4-g2 audit: 'state_rows', the spec field thin3-g2 renamed from 'state_names'; the old name left a function
            % of state rows only, cross_validate's estimator, without its models)
            if isfield(spec, 'state_rows') || isfield(spec, 'handle_names')
                % lane forms-b round 2: state handles as models (the caller's own given one kept)
                [onames, outs] = mojolearn.Model.function_forms(onames, outs, spec, names, values);
            end
            % (thin6-g2, thin6-core M1 / M3: a function output's container (band, fold_sizes, members, npde_tests)
            % arrives nested from the core and is read above with the nested outputs; a scalar flag is the gateway's
            % logical by its BOOL dtype word: the 'container_names' wrap and the 'bool_outputs' map are deleted)
            % (the core's sizes outputs are left out of the RESULT and of the template's output_names: call_function
            % never answers them)
            if any(written)
                % lane w682b: the copies the core wrote of the arrays that are not "overwrite" (clip_grad_norm_'s
                % grads), after the outputs under their own names (the spec's 'returned', in its 'output_names'); an
                % "overwrite" array's values are the function's own output (nn.init's result)
                bases = strtok(akeys, '.');
                for r = 1:numel(spec.returned)  % driver-loop: over the function's returned arrays (one)
                    % (lane w682c: each copy as the core wrote it back, in MATLAB's order)
                    items = arrays(written & strcmp(bases, spec.returned{r}));
                    for q = 1:numel(items)  % driver-loop: over the array's items (a few)
                        if isstruct(items{q})
                            items{q} = items{q}.data;  % (lane w701: a stated-shape array's data, as MATLAB holds it)
                        end
                    end
                    onames{end + 1} = spec.returned{r}; %#ok<AGROW>
                    if any(spec.array_lists(strcmp(spec.array_names, spec.returned{r})))
                        outs{end + 1} = items(:); %#ok<AGROW>
                    else
                        outs{end + 1} = items{1}; %#ok<AGROW>
                    end
                end
            end
            mojolearn.internal.ml_warn(nt, nc);
        end

        function [names, values] = frame_given(names, values, keys)
            % lane w818 (the manifest's "python_frame"): a table given for the column names (keys{1}) is its variable
            % names, and its variables' types by the names pandas prints (keys{2}, unless given). The names and types
            % are read, never the data.
            j = find(strcmp(names, keys{1}), 1);
            if isempty(j) || ~istable(values{j}) || any(strcmp(names, keys{2})), return; end
            T = values{j};
            kinds = cell(1, width(T));
            for k = 1:width(T)  % driver-loop: over the table's variables
                kind = class(T.(k));
                switch kind
                    case 'double', kind = 'float64';
                    case 'single', kind = 'float32';
                    case 'logical', kind = 'bool';
                    case 'categorical', kind = 'category';
                    case 'datetime', kind = 'datetime64[ns]';
                    case 'duration', kind = 'timedelta64[ns]';
                    case {'cell', 'string', 'char'}, kind = 'object';
                end
                kinds{k} = kind;  % (int8 .. uint64 are pandas' names too)
            end
            values{j} = T.Properties.VariableNames;
            names{end + 1} = keys{2};
            values{end + 1} = kinds;
        end

        function [arrays, written] = fresh_arrays(akeys, arrays, spec)
            % lane w682b: THE FRESH ARRAYS of a call's arrays the core writes (the spec's 'inplace'; a list's items
            % keyed "<list>.<name>" by their list): an "overwrite" one (the core writes every element and reads none:
            % nn.init's tensor) zeros of its class and size, nothing copied in; any other one copy of its values
            % into an array only this call holds, in MATLAB's own column-major order at every rank (lane w682c: the
            % core copies it once into C order and writes it back into MATLAB's order after the call; deleted: the
            % permute into C order here and `written_value`'s permute back). An overwrite one above rank 2 goes shaped
            % in C order (the gateway's c_order, strides only: its values are never read, so nothing is reordered and
            % the core writes it by pointer, with no write-back pass). `written` marks the copies the call returns. A
            % stated-shape array (Model.shaped: a (2, 3, 1) weight, whose last extent MATLAB drops) gets a copy of its
            % data under the same stated shape (lane w701: it was passed as it was, so the core wrote the caller's own
            % data). Any other struct, a cell or a table is left as it is (nothing of the caller's is lent: the core
            % refuses it in its words). Once per array per call of such a function.
            written = false(1, numel(arrays));
            for k = 1:numel(arrays)  % driver-loop: over the call's arrays (a few)
                base = strtok(akeys{k}, '.');
                v = arrays{k};
                stated = isstruct(v) && isscalar(v) && isfield(v, 'mojolearn_shaped');
                if stated
                    held = v;
                    v = held.data;
                end
                % (audit w682d: a complex array too gets its own copy, `zeros(..., 'like', v)` keeps its complexity;
                % it was skipped and the caller's own data lent, which the core would write)
                if ~any(strcmp(spec.inplace, base)) || ~isnumeric(v) || issparse(v)
                    continue;
                end
                over = any(strcmp(spec.overwrite, base));
                w = zeros(size(v), 'like', v);
                if ~over
                    w(:) = v(:);
                end
                if stated
                    held.data = w;
                    held.c_order = over;
                    w = held;
                elseif over && ndims(v) > 2
                    w = struct('mojolearn_shaped', true, 'data', w, 'shape', size(v), 'c_order', true);
                end
                arrays{k} = w;
                written(k) = ~over;
            end
        end
    end

    methods (Static, Hidden)
        function varargout = gateway(varargin)
            % The MEX gateway itself (+mojolearn/+internal: the package's own, not a public name): the runtime tests'
            % probes (tests/run_stub_forms.m: a wrong ABI version, a wrong schema).
            [varargout{1:nargout}] = mojolearn.internal.mojolearn_mex(varargin{:});
        end

        function m = adopt(handle, family, estimator, fitted, params)
            % A model around a state handle the core made (a clone, a loaded file, a handle-valued attribute): of its
            % generated class where there is one, else of this class; freed once from here on.
            if nargin < 5
                params = cell(2, 0);
            end
            a = struct('ml_adopt', true, 'handle', handle, 'family', family, 'params', {params}, 'fitted', fitted);
            try
                m = feval(['mojolearn.' estimator], a);
            catch
                m = mojolearn.Model(estimator, a);
            end
        end

        function ready()
            % The library loaded and checked against the schema the generated classes were made from, once.
            persistent done;
            if isempty(done)
                mojolearn.Model.toolbox_library();
                c = mojolearn.internal.ml_generated();
                mojolearn.internal.mojolearn_mex('load', c.schema_hash);
                done = true;
            end
        end

        function toolbox_library()
            % THE TOOLBOX'S OWN LIBRARY (matlab/package_toolbox.m): an installed toolbox file carries the CPU core
            % library of each platform in lib/<computer('arch')>/ beside +mojolearn, and its MEX names no directory
            % (build_mojolearn('-relocatable')). When MOJOLEARN_LIB_DIR is not set, it is set to that directory here,
            % once per session (from ready, before the gateway's first load reads it); a MOJOLEARN_LIB_DIR the user
            % set wins (a GPU archive, a development build), as does MOJOLEARN_RUNTIME_LIB_DIR. A checkout (no lib/
            % beside +mojolearn) is left as it was: its MEX carries the directories build_mojolearn wrote.
            if ~isempty(getenv('MOJOLEARN_LIB_DIR'))
                return;
            end
            root = fileparts(fileparts(mfilename('fullpath')));   % <root>/+mojolearn/Model.m
            if ~exist(fullfile(root, 'lib'), 'dir')
                return;
            end
            libdir = fullfile(root, 'lib', computer('arch'));
            if ~exist(fullfile(libdir, 'columns.json'), 'file')
                error('mojolearn:RuntimeError', ['mojolearn: this toolbox carries no core library for %s (%s): it ' ...
                      'supports Linux x86-64 and macOS on Apple silicon; set MOJOLEARN_LIB_DIR to the lib directory ' ...
                      'of a Mojolearn native archive for this platform'], computer('arch'), libdir);
            end
            setenv('MOJOLEARN_LIB_DIR', libdir);
        end

        function c = consts()
            persistent cache;
            if isempty(cache)
                cache = mojolearn.internal.ml_generated();
            end
            c = cache;
        end

        function v = int_answer(v, name)
            % An int64 answer of a parameter whose definition bounds it to 32 bits (the generated int32_names,
            % core/schema/int_ranges/int_ranges.json) as an int32, the same type on every dataset; a value outside int32
            % is the core's defect, refused (int32() would saturate it in silence). Every other value as it is.
            if isa(v, 'int64') && ~isempty(v) && any(strcmp(mojolearn.Model.consts().int32_names, name))
                w = int32(v);
                if any(int64(w(:)) ~= v(:))
                    error('mojolearn:range', 'mojolearn core: %s holds %d, outside the 32-bit range its schema states', ...
                          name, v(find(int64(w(:)) ~= v(:), 1)));
                end
                v = w;
            end
        end

        function s = schema_of(estimator)
            % The generated data of an estimator (+mojolearn/+internal/ml_schema_data.m, ONE data file of every
            % estimator's schema: lane adapters-thin Layer 2), read once per name per session; an estimator the MATLAB
            % classes do not offer (a state the core handed out) has the empty schema.
            persistent cache;
            if isempty(cache)
                cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
            end
            if isKey(cache, estimator)
                s = cache(estimator);
                return;
            end
            % (lane wire-gen2, C56: a named constructor "Class.ctor" has its data under 'Class__ctor')
            s = mojolearn.internal.ml_schema_data(strrep(estimator, '.', '__'));
            if isempty(s)
                s = mojolearn.Model.empty_schema(estimator);
            end
            cache(estimator) = s;
        end

        function a = construct_named(entry, args)
            % lane wire-gen2 (C56): a named constructor ("Embedding.from_pretrained") by the ENTRY's name: its own
            % params (its schema file), the core's NEW by that name making a state of the class it constructs; the
            % answer is the adopt struct the class's constructor takes (mojolearn.Embedding(a)).
            mojolearn.Model.ready();
            entry = mojolearn.Model.text_of(entry, 'constructor');
            s = mojolearn.Model.schema_of(entry);
            [names, values] = mojolearn.Model.pairs(args, [entry '()']);
            [h, f] = mojolearn.Model.construct(entry, s, names, values);
            a = struct('ml_adopt', true, 'handle', h, 'family', f, 'params', {[names; values]}, 'fitted', false);
        end

        function m = from_framework(framework, model, mode, varargin)
            % mojolearn.Model.from_framework(framework, model, mode, Name, Value, ...): a model made from another
            % framework's model description: framework 'parsnip' (tidymodels' model, such as 'logistic_reg', and
            % mode, such as 'classification'), its main arguments by that framework's names and its engine arguments
            % by the estimator's. The core chooses the estimator and converts the arguments; the model is of the
            % class the core names.
            % (lane thin9-g2, mrun2-g2: one gateway call, mojolearn_estimator_new_framework)
            mojolearn.Model.ready();
            [names, values] = mojolearn.Model.pairs(varargin, 'from_framework()');
            [h, f, cls] = mojolearn.internal.mojolearn_mex('new_framework', ...
                mojolearn.Model.text_of(framework, 'framework'), mojolearn.Model.text_of(model, 'model'), ...
                mojolearn.Model.text_of(mode, 'mode'), names, values, []);
            m = mojolearn.Model.adopt(h, f, cls, false, [names; values]);
        end

        function s = empty_schema(estimator)
            s = struct();
            s.name = estimator;
            s.role = '';
            s.family = '';
            s.construct_input = '';
            s.param_names = {};
            s.param_types = {};
            s.readings = {};
            s.attributes = {};
            s.states = {};
            s.as_names = {};
            s.as_dtypes = [];
            s.compose_names = {};
            s.compose_specs = {};
            s.method_names = {};
            s.method_info = {};
        end

        function mi = method_schema(s, method)
            % The generated data of one method (its call form, outputs, keyword types, positional names), or the
            % defaults for a method the schema does not list (the core then answers or refuses it by name).
            k = find(strcmp(s.method_names, method), 1);
            if ~isempty(k)
                mi = s.method_info{k};
                return;
            end
            mi = struct('call', '', 'outputs', {{}}, 'param_names', {{}}, 'param_types', {{}}, ...
                        'positional', {{}}, 'result_object', {{}});
        end

        function core = core_method(estimator, method)
            % [op fit_output inputs output output_dtype role query] of a method: the core's words, read ONCE per
            % (estimator, method) per session (a fact of the schema).
            persistent cache;
            if isempty(cache)
                cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
            end
            key = [estimator '.' method];
            if isKey(cache, key)
                core = cache(key);
                return;
            end
            core = mojolearn.internal.mojolearn_mex('method', estimator, method);
            cache(key) = core;
        end

        function o = core_outputs(estimator, method)
            % The method's outputs (names, dtypes, ranks), read once per (estimator, method) per session.
            persistent cache;
            if isempty(cache)
                cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
            end
            key = [estimator '.' method];
            if isKey(cache, key)
                o = cache(key);
                return;
            end
            [names, dtypes, ranks] = mojolearn.internal.mojolearn_mex('method_outputs', estimator, method);
            o = struct('names', {names}, 'dtypes', dtypes, 'ranks', ranks);
            cache(key) = o;
        end

        function [h, f, held] = construct(estimator, s, names, values, keys, arrays, x, positions)
            % The core's NEW by name: the values sorted by their parameters' manifest types (the gateway), nested
            % models as their state handles (the core clones them), a search's param_grid as ONE TREE value (ABI 14,
            % lane adapters2: typed "tree" for the gateway; the core checks every candidate in the construction).
            % (lane adopt-r-matlab, core-forms B5: no manifest value type is sent, only the 'tree' tag of a param_grid
            % reading, `tree_types`; the core reads every other value by its parameter's type)
            types = mojolearn.Model.tree_types(names, s);
            core_values = cell(1, numel(values));
            for k = 1:numel(names)  % driver-loop: over the construction's parameters
                if strcmp(types{k}, 'tree') && ~isempty(values{k})
                    core_values{k} = mojolearn.Model.tree_value(values{k});
                else
                    types{k} = '';
                    core_values{k} = mojolearn.Model.core_value(values{k});
                end
            end
            % lane thin8-g2 (capi-root2 J3): the construction's positions are given from 1: the reserved
            % "__index_base__" 1 (as every function call sends it); the core takes the schema's position params from 1
            % once (-1 "no position" kept). (Deleted: the gateway's BASE1 mark per position param at a construction.)
            names = [names, {'__index_base__'}];
            core_values = [core_values, {int64(1)}];
            types = [types, {''}];
            % (adapters3: the construction's array block and X in the same call, 'new_block'; none: 'new')
            held = {};
            if nargin < 5 || (isempty(keys) && isempty(x))
                [h, f] = mojolearn.internal.mojolearn_mex('new', estimator, names, core_values, types);
            else
                [h, f, held] = mojolearn.internal.mojolearn_mex('new_block', estimator, names, core_values, types, ...
                                                                keys, arrays, x, positions);
            end
        end

        function v = tree_value(v)
            % A nested value for the gateway's TREE (a param_grid: structs, cells, numbers, texts): every model inside
            % it as {ml_estimator: its state handle}, MATLAB's string and categorical as texts. Structure only.
            if isa(v, 'mojolearn.Model')
                v = mojolearn.Model.core_value(v);
            elseif isstruct(v)
                for e = 1:numel(v)  % driver-loop: over the value's dicts
                    fs = fieldnames(v);
                    for k = 1:numel(fs)
                        v(e).(fs{k}) = mojolearn.Model.tree_value(v(e).(fs{k}));
                    end
                end
            elseif iscell(v)
                v = cellfun(@(x) mojolearn.Model.tree_value(x), v, 'UniformOutput', false);
            elseif isa(v, 'categorical') || mojolearn.Model.is_string(v)
                v = cellstr(v);
                if numel(v) == 1
                    v = v{1};
                end
            end
        end

        function m = make(estimator, args)
            % A new model of `estimator` from name-value args: of its generated class where there is one.
            try
                m = feval(['mojolearn.' estimator], args{:});
            catch err
                % (wave 17, matlab.log: GNU Octave raised "feval: function 'mojolearn.LanguageModel' not found" (a named
                % constructor, the class's static method, has no file of its own) with no identifier, so the base
                % class was never tried: 12 member cases. An answer naming this estimator as not found is that case.)
                missing = any(strcmp(err.identifier, {'MATLAB:undefinedVarOrClass', 'MATLAB:UndefinedFunction', ...
                                                      'Octave:undefined-function'})) || ...
                          (~isempty(strfind(err.message, ['mojolearn.' estimator])) && ...
                           ~isempty(strfind(err.message, 'not found')));
                if missing
                    m = mojolearn.Model(estimator, args{:});
                else
                    rethrow(err);
                end
            end
        end

        function types = tree_types(names, s)
            % lane adopt-r-matlab (core-forms B5): the one tag the gateway reads beside a value: 'tree' for a parameter
            % read as a param_grid (the schema's reading: the grid goes as ONE TREE value), '' for every other (the core
            % reads it by its parameter's stated type). (Deleted: `types_of`, each name's manifest value type, which the
            % gateway read to choose a value's kind.)
            types = repmat({''}, 1, numel(names));
            for k = 1:numel(names)  % driver-loop: over the named values (once per construction / set_params)
                j = find(strcmp(s.param_names, names{k}), 1);
                if ~isempty(j) && strcmp(s.readings{j}, 'param_grid')
                    types{k} = 'tree';
                end
            end
        end

        function v = core_value(v)
            % One MATLAB value in the form the gateway sorts into the core's kinds: a model as its state handle, a
            % list of models (with 'drop' / 'passthrough', or {name, model} pairs, or a struct of models) as an
            % estimator list, a function handle as its text (the core refuses a callable in the parameter's words: no
            % callbacks), a datetime as int64 nanoseconds, a string as char / a cell of texts, a categorical as a
            % cell of texts. Every other value as it is (the gateway reads it by its parameter's type).
            c = mojolearn.Model.consts();
            if isa(v, 'mojolearn.Model')
                v = struct('ml_estimator', v.live());
            elseif iscell(v) && ~isempty(v) && mojolearn.Model.is_model_list(v)
                % ABI 15 (lane adapters-thin, K7 row 36): the names AS GIVEN, '' for an unnamed item (a model or a word
                % among {name, model} pairs); the core decides all-or-none in its words
                n = numel(v);
                hs = zeros(n, 1, 'int64');
                names = repmat({''}, 1, n);
                for k = 1:n
                    e = v{k};
                    if iscell(e) && numel(e) == 2 && ischar(e{1})
                        names{k} = e{1};
                        e = e{2};
                    end
                    hs(k) = mojolearn.Model.list_word(e, c);
                end
                if all(cellfun(@isempty, names))
                    names = {};
                end
                v = struct('ml_estimators', hs, 'ml_names', {names});
            elseif isstruct(v) && isscalar(v) && ~isempty(fieldnames(v)) && ...
                    all(cellfun(@(e) isa(e, 'mojolearn.Model') || ischar(e), struct2cell(v))) && ...
                    any(cellfun(@(e) isa(e, 'mojolearn.Model'), struct2cell(v)))
                names = fieldnames(v)';
                items = struct2cell(v);
                hs = zeros(numel(items), 1, 'int64');
                for k = 1:numel(items)
                    hs(k) = mojolearn.Model.list_word(items{k}, c);
                end
                v = struct('ml_estimators', hs, 'ml_names', {names});
            elseif isa(v, 'function_handle')
                % (lane adapters-thin K7 rows 7, 8: explicit folds {{train, test}, ...} are a nested cell like any
                % other, ONE TREE with MOJOLEARN_VALUE_BASE1 in the gateway; `is_fold_pairs` / `fold_pairs` deleted)
                v = struct('ml_callable', func2str(v));
            elseif isa(v, 'datetime')
                v = struct('ml_datetime_ns', mojolearn.Model.nanoseconds(v));
            elseif isa(v, 'categorical')
                v = cellstr(v);
            elseif mojolearn.Model.is_string(v)
                if isscalar(v)
                    v = char(v);
                else
                    v = cellstr(v);
                end
            end
        end

        function tf = is_model_list(v)
            % A cell with one model in it, or {name, item} pairs whose every item is a model or 'drop' /
            % 'passthrough' (all 'drop' included: the core answers scikit-learn's all-dropped words).
            word = @(e) ischar(e) && any(strcmp(e, {'drop', 'passthrough'}));
            tf = any(cellfun(@(e) isa(e, 'mojolearn.Model') || ...
                                   (iscell(e) && numel(e) == 2 && isa(e{2}, 'mojolearn.Model')), v(:)')) || ...
                 all(cellfun(@(e) iscell(e) && numel(e) == 2 && ischar(e{1}) && ...
                                  (isa(e{2}, 'mojolearn.Model') || word(e{2})), v(:)'));
        end

        % (Deleted, lane adopt-r-matlab (core-forms B1): `keyed_map`, a keyed STATE attribute's containers.Map built from
        % two reads: the core answers the named states whole, `present_models` maps them.)

        function items = cell_items(v)
            % The items of a read as a cell row (a cell's own items; an array's elements in Python's row-major order).
            if iscell(v)
                items = v(:)';
            elseif ischar(v)
                items = {v};
            elseif ismatrix(v) && ~isvector(v)
                items = num2cell(reshape(v.', 1, []));
            else
                items = num2cell(v(:)');
            end
        end

        function [onames, outs] = function_forms(onames, outs, spec, names, values)
            % lane forms-b round 2 (wiring-core's function output keys): an output of NEW state handles the core
            % answers as (family, handle) rows ("state_rows": cross_validate's estimator; thin2-core rows 16-17) as a column cell of models that own them (handle 0, a
            % failed fit: []); a scalar state handle ("handle_family": check_cv's splitter) as a model, the caller's own
            % object when it is the handle the caller gave as "given_param" (never adopted twice), 0 as [].
            % Layout and ownership only.
            if isfield(spec, 'state_rows')
                for s = 1:numel(spec.state_rows)  % driver-loop: over the state outputs
                    i = find(strcmp(onames, spec.state_rows{s}), 1);
                    if isempty(i) || isequal(outs{i}, [])
                        continue;
                    end
                    rows = int64(outs{i});
                    if isvector(rows) && numel(rows) == 2
                        rows = reshape(rows, 1, 2);  % (one row read as a vector)
                    end
                    models = cell(size(rows, 1), 1);
                    for k = 1:size(rows, 1)  % driver-loop: over the states (one adoption each)
                        if rows(k, 2) ~= 0
                            cls = mojolearn.internal.mojolearn_mex('class', rows(k, 2));
                            models{k} = mojolearn.Model.adopt(rows(k, 2), double(rows(k, 1)), cls, true);
                        end
                    end
                    if isfield(spec, 'state_one') && any(strcmp(spec.state_one, spec.state_rows{s})) && ...
                            numel(models) == 1
                        % audit w632a: a function whose one output is ONE new state (read_h5ad's adata) answers the
                        % model itself, of its generated class, as Python's does (a cell of one was not)
                        outs{i} = models{1};
                    else
                        outs{i} = models;
                    end
                end
            end
            if isfield(spec, 'handle_names')
                for s = 1:numel(spec.handle_names)  % driver-loop: over the handle outputs
                    i = find(strcmp(onames, spec.handle_names{s}), 1);
                    if isempty(i) || isequal(outs{i}, [])
                        continue;
                    end
                    if ischar(outs{i})
                        g = find(strcmp(names, outs{i}), 1);
                        if isempty(g) || ~isa(values{g}, 'mojolearn.Model')
                            error('mojolearn:given', 'Missing caller model for %s.', outs{i});
                        end
                        outs{i} = values{g};
                        continue;
                    end
                    h = int64(outs{i}(1));
                    if h == 0
                        outs{i} = [];
                        continue;
                    end
                    cls = mojolearn.internal.mojolearn_mex('class', h);
                    outs{i} = mojolearn.Model.adopt(h, spec.handle_families(s), cls, false);
                end
            end
            % (thin3-g2: no families output to cut: the core leaves it out of the RESULT)
        end

        % (lane adapters-thin K3: the function `split_outputs`, the cut by lengths / ends / offsets, deleted: the core
        % cuts a "split_by" output into "<out>.<j>" fields and call_function_all reads it nested)

        function w = list_word(e, c)
            % A list item: a model's state handle, or 'drop' / 'passthrough' as the core's words.
            if isa(e, 'mojolearn.Model')
                w = e.live();
            elseif ischar(e) && isfield(c.list_words, e)
                w = int64(c.list_words.(e));
            else
                error('mojolearn:adapter', 'a list of estimators holds models, ''drop'' or ''passthrough''');
            end
        end

        function t = nanoseconds(d)
            % A datetime as int64 nanoseconds since 1970-01-01 (exact: no double of nanoseconds is formed).
            t = convertTo(d, 'epochtime', 'Epoch', '1970-01-01', 'TicksPerSecond', 1e9);
            t = int64(t);
        end

        function d = datetimes(ticks)
            % ABI 15 (lane forms-b): int64 nanosecond ticks from 1970-01-01, as the core converted them
            % (mojolearn_estimator_get_param_times), wrapped as a datetime of the same shape; the core's NaT
            % (INT64_MIN) is NaT. A change of type only; Octave (no datetime class) keeps the ticks.
            if ~exist('datetime', 'class') && ~exist('datetime', 'file')
                d = ticks;
                return;
            end
            nat = ticks == intmin('int64');
            ticks(nat) = 0;
            d = datetime(ticks, 'ConvertFrom', 'epochtime', 'Epoch', '1970-01-01', 'TicksPerSecond', 1e9);
            d(nat) = NaT;
        end

        function tf = is_string(v)
            % a MATLAB string (Octave has no string class: false there)
            persistent has;
            if isempty(has)
                has = exist('isstring', 'builtin') + exist('isstring', 'file') > 0;
            end
            tf = has && isstring(v);
        end

        function t = text_of(v, what)
            if mojolearn.Model.is_string(v) && isscalar(v)
                v = char(v);
            end
            if ~ischar(v)
                error('mojolearn:adapter', '%s is a text', what);
            end
            t = v;
        end

        function [names, values] = pairs(args, where)
            % Name-value pairs (char or string names) as two cell rows.
            if mod(numel(args), 2) ~= 0
                error('mojolearn:TypeError', '%s takes its parameters as name-value pairs', where);
            end
            names = cell(1, numel(args) / 2);
            values = cell(1, numel(args) / 2);
            for k = 1:numel(names)
                n = args{2 * k - 1};
                if mojolearn.Model.is_string(n) && isscalar(n)
                    n = char(n);
                end
                if ~ischar(n)
                    error('mojolearn:TypeError', '%s takes its parameters as name-value pairs (a name is a text)', where);
                end
                names{k} = n;
                values{k} = args{2 * k};
            end
        end

        function v = given_object(v)
            % An object given as an argument (minimize's hess_strategy, a BFGS object) is the array of its class; any other
            % value as it is.
            if isstruct(v) && isscalar(v) && isfield(v, 'ml_given')
                v = v.ml_given;
            end
        end

        function goes = beside_objects(values)
            % What goes with the objects among a call's arguments, {argument, value; ..}: cdeint's control path is the array
            % of its coefficients (given_object) with its knots and its interpolation.
            goes = cell(0, 2);
            for k = 1:numel(values)  % small-loop(one call's arguments)
                v = values{k};
                if isstruct(v) && isscalar(v) && isfield(v, 'ml_beside')
                    goes = [goes; v.ml_beside]; %#ok<AGROW>
                end
            end
        end

        function [pos, names, values] = split_args(args, where)
            % The leading arguments that are not text (positional), then name-value pairs.
            k = 1;
            while k <= numel(args) && ~ischar(args{k}) && ~(mojolearn.Model.is_string(args{k}) && isscalar(args{k}))
                k = k + 1;
            end
            pos = args(1:k - 1);
            [names, values] = mojolearn.Model.pairs(args(k:end), where);
        end

        function [X, y, w, kw] = method_args(args, inputs, mi)
            % A method's arguments: the leading positional ones fill the method's positional names in Python's order
            % (the manifest's: X, y, sample_weight, then Python's positional keywords), else X then y by the core's
            % input mask (a method without X but with y takes y first: a label transformer, a forecaster's series);
            % then name-value pairs. sample_weight is the weights where the method takes them, every other name a
            % keyword the core checks.
            c = mojolearn.Model.consts();
            [pos, names, values] = mojolearn.Model.split_args(args, 'a method');
            slots = mi.positional;
            if isempty(slots)
                xless = ~bitand(inputs, c.inputs.X) || bitand(inputs, c.inputs.no_x);
                if xless && bitand(inputs, c.inputs.y)
                    slots = {'y'};
                else
                    slots = {'X', 'y'};
                end
            end
            if numel(pos) > numel(slots)
                error('mojolearn:TypeError', 'this method takes %d positional arguments but %d were given', ...
                      numel(slots), numel(pos));
            end
            names = [slots(1:numel(pos)), names];
            values = [pos, values];
            X = [];
            y = [];
            w = [];
            kw = cell(2, 0);
            for k = 1:numel(names)
                switch names{k}
                    case 'X'
                        X = values{k};
                    case 'y'
                        y = values{k};
                    case 'sample_weight'
                        if bitand(inputs, c.inputs.sample_weight)
                            w = values{k};
                        else
                            kw(:, end + 1) = {names{k}; values{k}}; %#ok<AGROW>
                        end
                    otherwise
                        kw(:, end + 1) = {names{k}; values{k}}; %#ok<AGROW>
                end
            end
            if isa(X, 'datetime')
                X = struct('ml_datetime_ns', mojolearn.Model.nanoseconds(X));
            elseif isa(X, 'table')
                % lane forms-c: THE TABLE X, for every method; the core refuses it in its words for a method that takes
                % X as an array (lane core12; lane del-g2 deleted the `x_table` test here)
                X = mojolearn.Model.table_in(X);
            end
            % (lane thin8-g2, capi-root2 M1 X4: an n x c x h x w X goes as MATLAB holds it, one descriptor; the core
            % takes it for a method of images and refuses a rank another method does not take, in its words. Deleted:
            % the rank-4 refusal by the input mask here.)
        end

        % (Deleted, lane runtime-decisions: exog_rows and series_of, the regressors' layout by the series count; the
        % core takes exog in any rank: core/member_call_forms.mojo member_call_exog, tsa/forecast_member.mojo
        % forecast_exog_rows.)

        function y = labels(y)
            % Any y in MATLAB's types the gateway passes (THE LABELS RULE: no adapter encodes; ABI 14: nothing routed,
            % the core reads y by the method's schema): texts (a cell, a string or categorical array) as a column cell,
            % logical and numbers as they are (thin4-g2, row 29: a logical y goes as MOJOLEARN_DTYPE_BOOL, the
            % gateway's ml_y_of; its double() copy is deleted); a vector as a column, a matrix as it is.
            if isa(y, 'categorical') || mojolearn.Model.is_string(y)
                y = cellstr(y);
            end
            if isvector(y) || isempty(y)
                y = y(:);
            end
        end

        function v = array_value(v)
            % One function array in the form the gateway reads (a string array as a cell of texts, a categorical as
            % its texts, a datetime as int64 nanoseconds; lane forms-c: a table as THE TABLE X, taken by the core as
            % a fit's eval_set X and refused in words as any other array).
            if isa(v, 'categorical')
                v = cellstr(v);
            elseif mojolearn.Model.is_string(v)
                v = cellstr(v);
            elseif isa(v, 'datetime')
                v = struct('ml_datetime_ns', mojolearn.Model.nanoseconds(v));
            elseif isa(v, 'table')
                v = mojolearn.Model.table_in(v);
            elseif isstruct(v) && all(isfield(v, {'data', 'indices', 'indptr', 'shape'}))
                % lane w791: a function's own sparse answer (the struct of its CSR parts: splu's L and U) goes back in as
                % the MATLAB sparse matrix the core writes of it (the gateway's 'sparse')
                v = mojolearn.internal.mojolearn_mex('sparse', v.data, v.indices, v.indptr, v.shape);
            end
        end

        function t = table_in(T)
            % lane forms-c: THE TABLE X (capi/mojolearn_core.h "A TABLE X"): a MATLAB table as the struct the gateway
            % lays out as ONE mojolearn_table of column pieces (mojolearn_mex.c `ml_table_of`). Each variable goes as
            % MATLAB holds it: numeric and logical variables (any width) as numbers, lent by pointer; a cell variable
            % (cellstr) as text cells; a string variable as a cellstr with [] where it is <missing> (the gateway's
            % NONE); a categorical variable as its codes (uint32, counting from 1, 0 for <undefined>: the
            % gateway's MOJOLEARN_COLUMN_ONE_BASED) and its categories in code order. Nothing is encoded, sorted or
            % parsed here: the core keys the categories (GradientBoosting's cat_features). LIFETIME: the struct holds
            % the variables' arrays, so they stay alive until the gateway's call returns.
            n = width(T);
            vars = cell(1, n);
            cats = cell(1, n);
            for j = 1:n  % driver-loop: over the table's variables
                v = T.(j);
                if isa(v, 'categorical')
                    cats{j} = categories(v);
                    % MATLAB's own codes (double: <undefined> is NaN, which uint32 makes 0); one conversion by MATLAB
                    v = uint32(double(v));
                elseif mojolearn.Model.is_string(v)
                    missing = ismissing(v);
                    v(missing) = "";
                    v = cellstr(v);
                    v(missing) = {[]};
                end
                vars{j} = v;
            end
            t = struct('mojolearn_table', true, 'rows', height(T), 'vars', {vars}, 'categories', {cats});
        end

        function v = rich_array(v, dtypes) %#ok<INUSD>
            % lane wire-gen (C54): one array of a method's block as the gateway reads it (array_value), AS MATLAB
            % HOLDS IT. An array the method declares float32 only is a model's weights or state: the core refuses a
            % double one by its name and never rounds it (capi/mojolearn_core.h, mojolearn_member_call_named's ARRAY
            % BLOCK; lane w65-f32-weights): the user gives it as single(). (thin6-g2b: the double -> single narrowing
            % here is deleted: the narrowing is the user's choice, not the adapter's.)
            v = mojolearn.Model.array_value(v);
        end

        function v = rich_value(v)
            % lane wire-gen (ABI 13): a session tensor as its id (an INT), several (a cell or an array of
            % mojolearn.Tensor) as {ml_tensors: int64 ids} (TENSORS), a cell of uint8 vectors as {ml_bytes: ...}
            % (BYTES: byte strings that may hold NUL); any other value as it is
            if isa(v, 'mojolearn.Tensor')
                if isscalar(v)
                    v = int64(v.Id);
                else
                    v = struct('ml_tensors', int64(arrayfun(@(t) t.Id, v(:).')));
                end
            elseif iscell(v) && ~isempty(v) && all(cellfun(@(e) isa(e, 'mojolearn.Tensor'), v))
                v = struct('ml_tensors', int64(cellfun(@(t) t.Id, v(:).')));
            elseif iscell(v) && ~isempty(v) && all(cellfun(@(e) isa(e, 'uint8'), v))
                v = struct('ml_bytes', {v});
            end
            % (lane thin8-g2, core8 g2 #5: a cell of tuples (cells) is a nested value, ONE TREE packed by the gateway,
            % which the core decodes; deleted: the "\x1f"-joined tuple texts and `tuple_field`)
        end

        function v = table_columns(v)
            % A table given to an estimator of a session, with its variables' names: one of numbers as the matrix it is, any
            % other variable by variable in its order, one of texts or a categorical as the list of its cells (missing:
            % none). Layout only: the core keeps the names and reads the columns. Any other value as it is.
            if ~isa(v, 'table') || width(v) == 0
                return;
            end
            names = v.Properties.VariableNames;
            columns = cellfun(@(n) v.(n), names, 'UniformOutput', false);
            plain = cellfun(@(c) (isnumeric(c) || islogical(c)) && size(c, 2) == 1, columns);
            if all(plain)
                v = containers.Map({'@table', '@array'}, {names, v}, 'UniformValues', false);
                return;
            end
            for k = 1:numel(columns)  % small-loop(the table's variables)
                c = columns{k};
                if plain(k)
                    if isscalar(c)
                        columns{k} = {c};  % (one row: a list of one number, not a number)
                    end
                    continue;
                end
                if ~(iscellstr(c) || isa(c, 'string') || isa(c, 'categorical')) || size(c, 2) ~= 1
                    return;  % (a date, a variable of several columns: the table as a call without a session gives it)
                end
                gone = ismissing(c);
                cells = cellstr(c);
                cells(gone) = {[]};
                columns{k} = reshape(cells, 1, []);
            end
            v = containers.Map({'@table', '@columns'}, {names, columns}, 'UniformValues', false);
        end

        function [v, block] = function_args(v, block)
            % lane w885: a session call's arguments as the gateway's tree packer reads them: a tensor and a model (at any
            % depth of cells, structs and maps) marked as what they are, an array (lane w897) by its place in block, the
            % call's array block, where it goes as it is; every other value as it is.
            if isa(v, 'mojolearn.Tensor')
                v = struct('ml_tensor', int64(v.Id));
            elseif isa(v, 'mojolearn.SessionEstimator')
                t = v.session_tensor();
                v = struct('ml_tensor', int64(t.Id));
            elseif isa(v, 'mojolearn.Model')
                v = struct('ml_estimator', v.live());
            elseif ((isnumeric(v) || islogical(v)) && ~isempty(v) && (~isscalar(v) || issparse(v) || ~isreal(v))) ...
                    || (isstruct(v) && isscalar(v) && isfield(v, 'mojolearn_shaped')) ...
                    || (isstruct(v) && isscalar(v) && all(isfield(v, {'data', 'indices', 'indptr', 'shape'})) ...
                        && isnumeric(v.data)) || isa(v, 'table') || isa(v, 'categorical') || isa(v, 'datetime')
                block{end + 1} = v;
                v = struct('ml_item', int64(numel(block) - 1));
            elseif iscell(v)
                for k = 1:numel(v)  % small-loop(one list argument's items)
                    [v{k}, block] = mojolearn.Model.function_args(v{k}, block);
                end
            elseif isa(v, 'containers.Map')
                ks = keys(v);
                vs = values(v);
                for k = 1:numel(vs)  % small-loop(one mapping's members)
                    [vs{k}, block] = mojolearn.Model.function_args(vs{k}, block);
                end
                v = containers.Map(ks, vs, 'UniformValues', false);
            elseif isstruct(v) && isscalar(v) && isfield(v, 'ml_given')
                % an object that stands for the array it holds (BFGS: given_object), told from numbers by the core's mark
                goes = mojolearn.Model.beside_objects({v});
                [held, block] = mojolearn.Model.function_args(v.ml_given, block);
                v = containers.Map({'@held'}, {held}, 'UniformValues', false);
                for k = 1:size(goes, 1)  % small-loop(what goes with one object)
                    [held, block] = mojolearn.Model.function_args(goes{k, 2}, block);
                    v(goes{k, 1}) = held;
                end
            elseif isstruct(v) && isscalar(v)
                fields = fieldnames(v);
                for k = 1:numel(fields)  % small-loop(one mapping's members)
                    [v.(fields{k}), block] = mojolearn.Model.function_args(v.(fields{k}), block);
                end
            elseif mojolearn.Model.is_string(v) && isscalar(v)
                v = char(v);
            elseif mojolearn.Model.is_string(v)
                v = cellstr(v);
            end
        end

        function v = answer_part(names, tensors, whole)
            % One output of a session function: its tensor, or its parts together (a sparse matrix's data, indices,
            % indptr and shape; a list's items). Layout only.
            if numel(names) == 1 && strcmp(names{1}, whole)
                v = tensors{1};
                return;
            end
            part = cellfun(@(n) n(numel(whole) + 2:end), names(:).', 'UniformOutput', false);
            if isequal(sort(part), {'data', 'indices', 'indptr', 'shape'})
                at = @(n) tensors{strcmp(part, n)};
                v = mojolearn.sparse_tensor(at('data'), at('indices'), at('indptr'), at('shape'));
            elseif all(cellfun(@(p) all(p >= '0' & p <= '9'), part))
                v = tensors(:).';
            else
                v = cell2struct(tensors(:), part(:), 1);
            end
        end

        % (thin4-g2, D3: `digest_tree`, `digest_tree_node` and `tree_put`, the second value-tree packer, are deleted:
        % digest(value) hands the value to the gateway as {ml_digest: {value}}, packed by THE tree packer,
        % private/mojolearn_mex.c ml_tree_node with the leaf kinds (ml_tree_leaf, the same reading order). Last at
        % f1322d801b.)

        % (Deleted, lane w712: `text_value`, a second decoding of what the core answers as a text or a bool.)

        % (wave 27: the static `warn` moved to +internal/ml_warn.m, a package function the MEX's mexCallMATLAB
        % reaches under GNU Octave; every caller here calls it by its full name)

        function [kk, kv, kt] = keywords(kw, mi)
            % A method's keywords as the gateway's three cells (names, values in the core's form, manifest types).
            kk = kw(1, :);
            kv = cellfun(@(v) mojolearn.Model.core_value(v), kw(2, :), 'UniformOutput', false);
            kt = repmat({''}, 1, numel(kk));  % (lane adopt-r-matlab, B5: no value type: the core reads each by its type)
        end

        function out = result_value(names, values, mi, n, meta)
            % A RESULT's fields as the method's outputs: in Python's tuple order (the core's) when the method has
            % several, else the one nested reading of the RESULT (`read_result`: VALUE its one field,
            % FIELDS a struct, dotted names nested: a nested_result method's "a.b" is s.a.b); new states adopted as
            % models. A cell of n outputs. (lane adapters-thin K1 / K6: the "one field -> the value" rule of its own and
            % the "a__b" nesting deleted)
            if nargin < 5
                meta = [];
            end
            values = cellfun(@(v) mojolearn.Model.adopt_field(v), values, 'UniformOutput', false);
            out = cell(1, n);
            if numel(mi.outputs) > 1
                % (wave 32: a RESULT whose every field path starts at an item segment, "0" / "0.1", is THE LIST FORM's
                % root: a split's (train, test) pairs, MultiLabelBinarizer.inverse_transform's label sets cut by the
                % core, Generator.dropout's (y, key) pair. It is ONE answer, the list Python returns, whatever the
                % manifest's flat outputs (train / train_ends / ..., labels / counts): out{1} by the one nested reader,
                % the other outputs absent. Was field k placed as output k, so out{1} was the field "0.0" alone: box job
                % cpc1-0097 py265, lack_b2_mlb, p3nn2b_generator "the call holds no output 0")
                % (wave 33: asked with several outputs, [a, b] = ..., the list is spread item k to output k, as MATLAB
                % users expect and as before wave 32 for a flat list (fields "0", "1": Generator.dropout's y, key); a
                % nested list's items now come whole (a split's k-th (train, test) pair), not its k-th leaf field)
                if ~isempty(names) && all(cellfun(@(p) ischar(p) && ~isempty(regexp(p, '^\d+(\.|$)', 'once')), names))
                    v = mojolearn.Model.read_result(names, values, meta);
                    if n > 1 && isstruct(v) && isscalar(v)
                        v = struct2cell(v).';  % a root read as a mapping ("0", "1" with no "@nesting"): its items in order
                    end
                    if n > 1 && iscell(v)
                        out(1:min(n, numel(v))) = v(1:min(n, numel(v)));
                    else
                        out{1} = v;
                    end
                    return;
                end
                % (lane thin8-g2, core8 g2b J6: the fields arrive in Python's tuple order, the core's
                % `_result_in_output_order`, an output absent for these keywords left out as Python leaves it out;
                % deleted: the reorder by the manifest's outputs)
                for k = 1:min(n, numel(values))
                    out{k} = values{k};
                end
                % (thin-g2 audit: one output asked of a method of several is its FIRST output, as at ff270fa293; only
                % a nested result (dotted names: a nested_result method, which mi.nested marked before) is its struct)
                nested = any(cellfun(@(s) any(s == '.'), names)) || ...
                         (isstruct(meta) && isfield(meta, 'ml_form') && meta.ml_form(2) ~= 0);
                if nested && n == 1
                    out{1} = mojolearn.Model.read_result(names, values, meta);
                end
                return;
            end
            if ~isempty(names)
                out{1} = mojolearn.Model.read_result(names, values, meta);
            end
        end

        function v = formed_value(v)
            % A gateway answer the core presents as a RESULT (ml_formed: a struct of ml_form, names, values and the
            % nesting fields) read by `read_result`; any other answer as it is.
            if isstruct(v) && isscalar(v) && isfield(v, 'ml_form') && isfield(v, 'names')
                v = mojolearn.Model.list_or_value(mojolearn.Model.read_result(v.names, v.values, v));
            end
        end

        function v = list_or_value(v)
            % THE LIST FORM's answer (lane adapters-thin K2): the FIELDS root {"<output>": {arrays}} answers its one
            % list; any other reading as it is
            if isstruct(v) && isscalar(v) && numel(fieldnames(v)) == 1
                f = fieldnames(v);
                if iscell(v.(f{1}))
                    v = v.(f{1});
                end
            end
        end

        function v = read_result(names, values, meta)
            % THE ONE NESTED RESULT READER (ABI 15, lane adapters-thin K1; capi/mojolearn_core.h mojolearn_result_form,
            % the "@nesting" grammar of core/result_store.mojo): `meta` the gateway's ml_result_meta (ml_form [form,
            % nested]; nesting, nesting_forms, nesting_counts). VALUE (not nested): the one field itself ([] for
            % Python's None); FIELDS: a struct of the fields, dotted names nested (an item segment "0" a field 'x0'),
            % each "@nesting" path a cell row of its items (a tuple too: MATLAB has one cell); CSR (5): a MATLAB sparse
            % matrix. Every container attribute, list answer, nested_result method and cut / list function output
            % arrives this way. (Deleted: `contain` for attributes, `cell_items` / `typed_*` for attributes,
            % `split_outputs` x2, `fields_struct`'s nesting.)
            kind = 1;
            nested = false;
            if isstruct(meta) && isfield(meta, 'ml_form')
                kind = meta.ml_form(1);
                nested = meta.ml_form(2) ~= 0;
            end
            if kind == 6  % MOJOLEARN_RESULT_FORM_SHARED_TABLE
                % its keys decoded BY THE CORE (the gateway's 'keys': int64, double, logical, char; [] None) and held
                % under ONE key type chosen from every key. (Was the first key's type, the gateway decoding digits and
                % "%i" alone: a later text key "7" became the number 7, any other text or None NaN, a number key in a
                % text table a key type error.) Decoded once per session per table (+internal/ml_keys.m; was one MEX
                % call on every read).
                [texts, keys] = mojolearn.internal.ml_keys(strjoin(names(:)', '.'), names);
                numeric = cellfun(@(x) isnumeric(x) || islogical(x), keys) & ~cellfun(@isempty, keys);
                keyType = 'char';
                if ~isempty(keys) && all(cellfun(@(x) isa(x, 'int64'), keys))
                    keyType = 'int64';
                elseif ~isempty(keys) && all(numeric)
                    keyType = 'double';
                elseif any(numeric)
                    error('mojolearn:keys', ['mojolearn: this mapping has number and text keys (%s); a MATLAB ' ...
                          'containers.Map holds one key type'], strjoin(texts, ', '));
                end
                v = containers.Map('KeyType', keyType, 'ValueType', 'any');
                for k = 1:numel(keys)
                    key = texts{k};  % (a text key, or None: its text)
                    if strcmp(keyType, 'int64'), key = keys{k};
                    elseif strcmp(keyType, 'double'), key = double(keys{k});  % (True 1, False 0, as before)
                    end
                    v(key) = values{1};  % MATLAB shares the stored matrix by copy-on-write.
                end
                return;
            end
            values = cellfun(@(x) mojolearn.Model.adopt_field(x), values, 'UniformOutput', false);
            if kind == 0 && ~nested
                v = [];
                if ~isempty(values)
                    v = values{1};
                end
                return;
            end
            % the tree: a containers.Map per mapping node (keys in the core's order kept by `order`), leaves as read
            root = struct('keys', {{}}, 'vals', {{}});
            for k = 1:numel(names)  % driver-loop: over the RESULT's fields (once per call)
                root = mojolearn.Model.tree_place(root, mojolearn.Model.path_parts(names{k}), values{k});
            end
            if nested
                paths = meta.nesting;
                if ischar(paths), paths = {paths}; end
                % (MOJOLEARN_NESTING_LIST 1 / _TUPLE 2 are both MATLAB's cell row; lane adopt-r-matlab: _MAPPING 3,
                % count 0, an EMPTY mapping at that path, the core-forms AUDIT ADDENDA: an empty struct)
                forms = double(meta.nesting_forms);
                counts = double(meta.nesting_counts);
                % (the core lists the deepest paths first; lane w712, deleted: path_depth and the sort by it here)
                for k = 1:numel(paths)  % driver-loop: over the RESULT's nesting paths (a handful)
                    if forms(k) == 3
                        root = mojolearn.Model.tree_place(root, mojolearn.Model.path_parts(paths{k}), ...
                                                          struct('keys', {{}}, 'vals', {{}}));
                    else
                        root = mojolearn.Model.tree_list(root, mojolearn.Model.path_parts(paths{k}), counts(k));
                    end
                end
            end
            v = mojolearn.Model.tree_read(root);
            if kind == 5 && isstruct(v) && all(isfield(v, {'data', 'indices', 'indptr', 'shape'}))
                % MOJOLEARN_RESULT_FORM_CSR: the logical matrix's 0-based CSR as MATLAB's sparse matrix, written by the
                % core (the gateway's 'sparse')
                v = mojolearn.internal.mojolearn_mex('sparse', v.data, v.indices, v.indptr, v.shape);
            end
        end

        function parts = path_parts(p)
            % A dotted path's segments, each decoded BY THE CORE (THE KEY SEGMENTS: capi/mojolearn_core.h
            % mojolearn_result_key, through the gateway's 'keys', one MEX call per path and session: +internal/ml_keys.m
            % keeps it; was one MEX call on every read): a key's text, an int key's digits (an int key, or a list
            % item), a float key's repr; a bool key 'true' / 'false' (MATLAB's words, by the key's logical value) and
            % None 'None'.
            if isempty(p)
                parts = {};
                return;
            end
            [parts, keys] = mojolearn.internal.ml_keys(p);
            logical_key = cellfun(@islogical, keys);
            parts(logical_key) = lower(parts(logical_key));
        end

        function node = tree_place(node, parts, value)
            % value placed at its dotted path (a mapping node: struct('keys', {...}, 'vals', {...}))
            j = find(strcmp(node.keys, parts{1}), 1);
            if numel(parts) == 1
                if isempty(j)
                    node.keys{end + 1} = parts{1};
                    node.vals{end + 1} = value;
                else
                    node.vals{j} = value;
                end
                return;
            end
            if isempty(j)
                node.keys{end + 1} = parts{1};
                node.vals{end + 1} = struct('keys', {{}}, 'vals', {{}});
                j = numel(node.keys);
            end
            node.vals{j} = mojolearn.Model.tree_place(node.vals{j}, parts(2:end), value);
        end

        function node = tree_list(node, parts, n)
            % the node at `parts` made a cell row of its items "0" .. "n-1" (an item with no field an empty struct); a
            % leaf field (its elements) stays as read
            if isempty(parts)
                if isstruct(node) && isfield(node, 'keys')
                    items = cell(1, n);
                    for i = 1:n
                        j = find(strcmp(node.keys, sprintf('%d', i - 1)), 1);
                        if isempty(j)
                            items{i} = struct();
                        else
                            items{i} = node.vals{j};
                        end
                    end
                    node = struct('ml_list', {items});
                end
                return;
            end
            if ~(isstruct(node) && isfield(node, 'keys'))
                return;
            end
            j = find(strcmp(node.keys, parts{1}), 1);
            if isempty(j)
                node.keys{end + 1} = parts{1};
                node.vals{end + 1} = struct('keys', {{}}, 'vals', {{}});
                j = numel(node.keys);
            end
            node.vals{j} = mojolearn.Model.tree_list(node.vals{j}, parts(2:end), n);
        end

        function v = tree_read(node)
            % the tree as MATLAB's values: a mapping a struct (names made valid field names), a list a cell row (named tree_read: tree_value, above, is the value SENT; two methods of one name refused the class)
            if isstruct(node) && isfield(node, 'ml_list') && numel(fieldnames(node)) == 1
                v = cellfun(@(x) mojolearn.Model.tree_read(x), node.ml_list, 'UniformOutput', false);
            elseif isstruct(node) && isfield(node, 'keys') && isfield(node, 'vals') && numel(fieldnames(node)) == 2
                v = struct();
                for k = 1:numel(node.keys)
                    v.(mojolearn.Model.field_name(node.keys{k})) = mojolearn.Model.tree_read(node.vals{k});
                end
            else
                v = node;
            end
        end

        function v = adopt_field(v)
            % A RESULT field of new state handles ({ml_states, families, classes}) as models that own them.
            if isstruct(v) && isfield(v, 'ml_states')
                n = numel(v.ml_states);
                models = cell(n, 1);
                for k = 1:n
                    models{k} = mojolearn.Model.adopt(v.ml_states(k), v.families(k), v.classes{k}, true);
                end
                if n == 1
                    v = models{1};
                else
                    v = models;
                end
            end
        end

        function s = fields_struct(names, values, varargin)
            % Outputs by name as a struct (names made valid MATLAB field names). (lane adapters-thin K6: the "a__b"
            % nesting is gone: a nested_result RESULT arrives with dotted names, `read_result`)
            s = struct();
            for k = 1:numel(names)
                s.(mojolearn.Model.field_name(names{k})) = values{k};
            end
        end

        function f = field_name(name)
            if isvarname(name)
                f = name;
            else
                f = matlab.lang.makeValidName(name);
            end
        end

        function b = file_bytes(src)
            % A model file: its bytes (uint8) as given, or read from the path given.
            if isa(src, 'uint8')
                b = reshape(src, 1, []);
                return;
            end
            fid = fopen(mojolearn.Model.text_of(src, 'file'), 'r');
            if fid < 0
                error('mojolearn:adapter', 'cannot open %s', src);
            end
            closer = onCleanup(@() fclose(fid));
            b = fread(fid, Inf, '*uint8')';
        end

        function t = show(v)
            if ischar(v)
                t = ['''' v ''''];
            elseif isa(v, 'mojolearn.Model')
                t = [v.Estimator '(...)'];
            elseif isnumeric(v) && isscalar(v)
                t = num2str(v);
            elseif islogical(v) && isscalar(v)
                t = mat2str(v);
            elseif isempty(v)
                t = '[]';
            else
                t = sprintf('<%s>', class(v));
            end
        end
    end

    methods (Hidden)
        function s = schema(obj)
            s = mojolearn.Model.schema_of(obj.Estimator);
        end

        % (adapters3, item 4 / wire6 W6-4: bind_held and deliver_named, the second calls after the construction, are
        % deleted: the one-call construction 'new_block' carries their arrays)

        function h = live(obj)
            % The state handle, or the error that says why there is none.
            h = obj.Handle;
            if h == 0
                % lane adopt-r-matlab (core-forms B8b): the core's words for a closed model of its class, raised from
                % their parts as every refusal is (the gateway's 'closed': mojolearn_estimator_closed_text asked as a
                % refusal; mojolearn:RuntimeError). (Deleted: this file's own words for it.)
                mojolearn.internal.mojolearn_mex('closed', obj.Estimator);
            end
        end

        function warn_notices(obj)
            % The warnings a fit left (mojolearn_estimator_notice), as Python raises them at fit.
            [texts, cats] = mojolearn.internal.mojolearn_mex('notices', obj.Handle, obj.Family);
            mojolearn.internal.ml_warn(texts, cats);
        end

        function varargout = apply_plain(obj, method, core, mi, args)
            % One method call as `apply_method` routes it, its outputs as the core answers them (`apply_method` puts the
            % one output of a method the plan gives a container into it).
            if isfield(mi, 'rich') && ~isempty(mi.rich)
                % lane wire-gen (ABI 13): a method of the rich form (C54 array block, C55 outputs, C59 admit)
                [varargout{1:max(nargout, 1)}] = obj.call_rich(core, mi, args);
                return;
            end
            if isfield(mi, 'rich_kw') && ~isempty(mi.rich_kw) && ~isempty(mi.array_kw)
                % lane wire-gen2 (lack-a2 W10): a fit GIVEN keyword arrays (eval_set, group_id, ...) sends them in the
                % array block; a fit without them keeps its path
                texts = args(cellfun(@(v) ischar(v) || isa(v, 'string'), args));
                if any(ismember(mi.array_kw, cellfun(@char, texts, 'UniformOutput', false)))
                    mi.rich = mi.rich_kw;
                    [varargout{1:max(nargout, 1)}] = obj.call_rich(core, mi, args);
                    return;
                end
            end
            [X, y, w, kw] = mojolearn.Model.method_args(args, core(3), mi);
            % (lane runtime-decisions: exog goes as given; the core lays it out from any rank. Deleted: the
            % "exog_series_from" layout and its attribute read.)
            if isfield(mi, 'sparse_out') && mi.sparse_out && issparse(X)
                % lane wire-gen2 (C60 "output" "same" / "csr"): a sparse X answered sparse, from the RESULT
                varargout = {obj.sparse_answer(core, mi, X, y, w, kw)};
                return;
            end
            if core(1) == mojolearn.Model.OP_FIT || core(1) == mojolearn.Model.OP_PARTIAL_FIT
                [varargout{1:max(nargout, 1)}] = obj.fit_method(method, core, mi, X, y, w, kw);
            else
                [varargout{1:max(nargout, 1)}] = obj.call_method(method, core, mi, X, y, w, kw);
            end
        end

        function v = attribute_plain(obj, name, s)
            % One fitted attribute as the core presents it, `s` its class's schema (`attribute` puts an attribute the
            % plan gives a container into it).
            % (ABI 14, lane adapters2: an always-None attribute, a list and an int read with None items are the core's
            % presented form, mojolearn_estimator_attribute_form in the gateway's 'attribute': [], a column cell, a
            % column cell with [] items)
            % lane adapt2 (offer.attribute_answer): the class's constant (no read), the construction value (the record:
            % get_params), the hidden method's JSON document behind an attribute Python builds from it
            % MATLAB's own answers, no core read: the class's constant, the hidden method's JSON document behind
            % an attribute Python builds from it (a method call), the model itself (the manifest's "self")
            present = false;
            if isfield(s, 'answer_names')
                k = find(strcmp(s.answer_names, name), 1);
                if ~isempty(k)
                    switch s.answer_forms{k}
                        case 'class_value'
                            v = s.answer_values{k};
                            return;
                        case 'param'
                            present = true;
                        otherwise  % 'json_of': the hidden method's one JSON output, its text
                            method = s.answer_values{k};
                            v = obj.call_rich(mojolearn.Model.core_method(obj.Estimator, method), ...
                                              mojolearn.Model.method_schema(s, method), {});
                            return;
                    end
                end
            end
            if isfield(s, 'selves') && any(strcmp(s.selves, name))
                v = obj;
                return;
            end
            % lane adopt-r-matlab (core-forms B1): EVERY OTHER ANSWER THE CORE ASSEMBLES is one 'present'
            % (mojolearn_estimator_present): the construction's value as get_params writes it, a composed object
            % (monitor_: a struct of its fields), a text ("text": a char row), a
            % list of byte strings ("ragged_lengths": a column cell of uint8 rows), keyed states (a containers.Map), a
            % handle-valued attribute's models, a meta-estimator's RESULT attribute. (Deleted: `compose`'s 1 + 2k reads,
            % 'attribute_raw' reads, `keyed_map`'s two reads, `attribute_models`' 'attribute_states'.)
            text = isfield(s, 'text_names') && any(strcmp(s.text_names, name));
            ragged = isfield(s, 'raggeds') && any(strcmp(s.raggeds, name));
            if present || text || ragged || any(strcmp(s.compose_names, name)) || any(strcmp(s.states, name)) || ...
                    (isfield(s, 'keyed_names') && any(strcmp(s.keyed_names, name)))
                v = obj.present_value(name, s, present, ragged);
                return;
            end
            h = obj.live();
            want = -1;
            k = find(strcmp(s.as_names, name), 1);
            if ~isempty(k)
                want = s.as_dtypes(k);
            elseif any(strcmp(mojolearn.Model.consts().int32_names, name))
                % an integer attribute whose definition bounds it to 32 bits (core/schema/int_ranges/int_ranges.json):
                % an int32 on every dataset, the core's one conversion (a value outside int32 refused in its words);
                % every other integer is the int64 the core stores
                want = 2;  % MOJOLEARN_DTYPE_I32
            end
            % (the manifest's "as": the Python type where the stored dtype differs; -2 BOOL: read as stored, a logical)
            v = mojolearn.internal.mojolearn_mex('attribute', h, obj.Estimator, name, 0, max(want, -1));
            % ABI 15 (lane adapters-thin K4): a container attribute is the core's nested RESULT (a tuple / list a cell
            % row of items in their stated types, rows a column cell of rows, a CSR a MATLAB sparse matrix)
            formed = isstruct(v) && isscalar(v) && isfield(v, 'ml_form') && isfield(v, 'names');
            v = mojolearn.Model.formed_value(v);
            if formed && iscell(v) && ~isempty(v) && all(cellfun(@iscell, v(:)'))
                % (thin-g2 audit: rows are a COLUMN cell of cell rows, as `contain` made them at ff270fa293; the
                % nested reader makes every list a cell row)
                v = v(:);
            end
            if want == -2 && isnumeric(v)
                v = v ~= 0;
            end
            % (thin6-g2: classes_ of a fit on logical labels is what the core answers, BOOL -> logical, as in R; the
            % name test that made it double is deleted: one rule, the core's)
        end

        function varargout = fit_method(obj, method, core, mi, X, y, w, kw)
            % FIT (or PARTIAL_FIT) in place on the model's state: the inputs the method takes (a classifier's labels
            % handed to the core, which encodes them, keeps classes_ and predicts them back; a raw y as given; a fit
            % without X its series as one row), the keywords, and the training rows' output of a fit method (sized by
            % the core from this X). A fit whose outputs are a RESULT goes through call_named with op FIT.
            c = mojolearn.Model.consts();
            h = obj.live();
            partial = core(1) == mojolearn.Model.OP_PARTIAL_FIT;
            % ABI 14 (core-labels-out row 4; lane adapters2): y AS MATLAB HOLDS IT (`labels`: MATLAB's text types as a
            % cell of texts, a logical as 0 / 1), the mex passing MOJOLEARN_CLASSES_GIVEN: the core routes it by the
            % method's schema (labels encoded, targets cast, a y taken as given kept, a series in its form). (Lane
            % thin8-g2, capi-root2 J1: a y given to a method that reads none is sent too; the core ignores it, as
            % Python does, in mojolearn_member_fit and _call_named. Deleted: the input-mask test here.)
            if ~isempty(y) || iscell(y)
                y = mojolearn.Model.labels(y);
            end
            [kk, kv, kt] = mojolearn.Model.keywords(kw, mi);
            flags = partial * mojolearn.Model.OP_PARTIAL_FIT;
            ro = [];
            % (lane adopt-r-matlab, core-forms B2: a fit whose Python method returns a result object, the manifest's
            % "result_object" (STL's DecomposeResult), answers it in the same call's RESULT: one call, its fields by their
            % Python names; deleted: `result_object`, one attribute read per field after the fit)
            takes_ro = ~isempty(mi.result_object) && core(1) == mojolearn.Model.OP_FIT;
            if (core(4) == c.outputs.result || strcmp(mi.call, 'result') || takes_ro) && core(1) == mojolearn.Model.OP_FIT
                [~, ~, fn, fv, nt, nc, meta] = mojolearn.internal.mojolearn_mex('call_named', h, obj.Family, core(1), ...
                                                       core(2), X, y, w, kk, kv, kt, 0, [], [], 1);
                fv = cellfun(@(v) mojolearn.Model.adopt_field(v), fv, 'UniformOutput', false);  % (states first)
                mojolearn.internal.ml_warn(nt, nc);
                if takes_ro
                    ro = mojolearn.Model.fields_struct(fn, fv);
                    ro.model = obj;
                end
                out = mojolearn.Model.result_value(fn, fv, mi, max(nargout, 1), meta);
            elseif core(2) == 0 && any(cellfun(@(v) isstruct(v) && isscalar(v) && (isfield(v, 'ml_estimator') || ...
                    isfield(v, 'ml_estimators') || isfield(v, 'ml_tensors') || isfield(v, 'ml_bytes')), kv))
                % lane thin8-g2 (capi-root2 thin7 FOR 8, core8 item 1): a fit / partial_fit given models (tensors, byte
                % lists) as keywords goes through mojolearn_member_call_named, the entry that carries their handles
                % (mojolearn_member_fit takes none); the core routes y as given and fits. One scan of the few keywords.
                % (lane final-adapt: a "__classes__" class count goes to the plain fit: mojolearn_member_fit takes it,
                % core-audit3 C1 `_take_classes`; its call_named route is deleted)
                [~, ~, ~, ~, nt, nc] = mojolearn.internal.mojolearn_mex('call_named', h, obj.Family, core(1), 0, X, ...
                                                                        y, w, kk, kv, kt, 0, [], [], 0);
                mojolearn.internal.ml_warn(nt, nc);
                out = {[]};
            else
                % (lane adapters-thin K2: a training-rows output the core presents in a RESULT: TEXT labels, the list)
                out = {mojolearn.Model.formed_value(mojolearn.internal.mojolearn_mex('fit', h, obj.Family, X, y, w, ...
                                                                                     flags, core(2), kk, kv, kt))};
            end
            obj.warn_notices();
            obj.IsFitted = true;
            s = obj.schema();
            % (the labels come back from the core themselves: TEXT labels as a cell of texts, logical labels logical)
            returns_model = core(4) == c.outputs.self || any(strcmp(method, {'fit', 'partial_fit'}));
            if returns_model && ~isempty(ro)
                varargout = {ro};
            elseif returns_model
                varargout = {obj};
            else
                varargout = out;  % (thin4-g2, row 29: logical labels come back logical from the core: no map_output)
            end
            if numel(varargout) < max(nargout, 1)
                varargout(end + 1:max(nargout, 1)) = {[]};
            end
        end

        function varargout = call_method(obj, method, core, mi, X, y, w, kw)
            % One method over the model (predict, transform, score, every generated method): mojolearn_member_call for
            % a sized rows output or a scalar; mojolearn_member_call_named for a method with keywords, without X,
            % with several outputs or whose outputs are a RESULT.
            c = mojolearn.Model.consts();
            h = obj.live();
            if ~isempty(y) || iscell(y)
                y = mojolearn.Model.labels(y);  % (as MATLAB holds it: the core reads it in the form its fit took)
            end
            o = mojolearn.Model.core_outputs(obj.Estimator, method);
            form = core(4);
            if size(kw, 2) > 0 || isempty(X) || form == c.outputs.result || numel(o.names) > 1 || ~isempty(mi.call)
                [varargout{1:max(nargout, 1)}] = obj.call_named(core, mi, o, X, y, w, kw);
                return;
            end
            if form == c.outputs.scalar
                varargout = {mojolearn.internal.mojolearn_mex('call', h, obj.Family, core(1), core(7), X, y, w)};
                return;
            end
            % (the gateway sizes the answer of a described X in X's terms, as the core presents it; wave 32: for every
            % method, the 'xform' mark that limited it deleted)
            out = mojolearn.internal.mojolearn_mex('call', h, obj.Family, core(1), core(7), X, y, w);
            out = mojolearn.Model.formed_value(out);  % (lane adapters-thin K2: TEXT labels, THE LIST FORM)
            varargout = {out};  % (a list of one matrix per output, or the labels: the answer as the core gives it)
            if max(nargout, 1) > 1
                varargout(2:nargout) = {[]};
            end
        end

        function v = sparse_answer(obj, core, mi, X, y, w, kw)
            % lane wire-gen2 (C60 "output" "same" / "csr", contract A3.6): a method whose result keeps a sparse X's
            % form, called with the sparse X (its CSC read in place) and its answer kept in a RESULT: `data` in X's
            % stored order when the core keeps X's structure (MATLAB's stored order is find(X)'s), else the logical
            % matrix's 0-based CSR (indptr, indices, shape). Decoding, never computing.
            [kk, kv, kt] = mojolearn.Model.keywords(kw, mi);
            flags = 0;
            if core(7) >= 0
                flags = core(7) + 1;
            end
            fit = core(1) == mojolearn.Model.OP_FIT;
            if fit
                % lane w481: a fit output of a sparse X (fit_transform of Log1pTransformer, TotalCountNormalizer,
                % HighlyVariableGenes): op FIT with the fit output in the flags' query field, no dst and a RESULT (the
                % core's sparse RESULT fit); was the query word only (none), a plain fit that answered nothing
                flags = core(2);
            else
                % (audit w481a: a fit's y and weights go as `fit_method` sends them; a transform takes neither here)
                y = [];
                w = [];
            end
            [~, ~, fn, fv, nt, nc] = mojolearn.internal.mojolearn_mex('call_rich', obj.live(), obj.Family, core(1), ...
                flags, X, y, 0, w, kk, kv, kt, {}, {}, zeros(1, 0), {}, 1, {});
            mojolearn.internal.ml_warn(nt, nc);
            if fit
                obj.warn_notices();
                obj.IsFitted = true;
            end
            f = containers.Map('KeyType', 'char', 'ValueType', 'any');
            for k = 1:numel(fn)
                f(fn{k}) = fv{k};
            end
            % (written by the core into a new MATLAB sparse matrix, the gateway's 'sparse')
            if ~isKey(f, 'indptr') || ~isKey(f, 'indices')
                v = mojolearn.internal.mojolearn_mex('sparse', f('data'), X);
                return;
            end
            shape = size(X);
            if isKey(f, 'shape'), shape = f('shape'); end
            v = mojolearn.internal.mojolearn_mex('sparse', f('data'), f('indices'), f('indptr'), shape);
        end

        function varargout = call_rich(obj, core, mi, args, held_names)
            % lane wire-gen (ABI 13; docs/plans/WIRE_WAVE1_CONTRACT.md G2): THE RICH CALL. The leading arguments that
            % are not text fill the method's Python positions (mi.rich.order: an admit method's arrays then its values;
            % any other method its inputs then Python's positional keywords); more go to a *args array list; then
            % name-value pairs. The outputs: a tensor a mojolearn.Tensor of this session, an int its int64, a state the
            % model of its class (adopted at once), tensors a cell of mojolearn.Tensor, data its RESULT field (a text
            % decoded), a scalar the call's value; several in Python's order.
            r = mi.rich;
            % lane adapt2 (nn2b2 W1): the arrays filled from the model's held arrays (the method's "held" ones, or the
            % delivering method's list at binding)
            if nargin < 5
                held_names = {};
            end
            if isfield(r, 'held')
                held_names = [held_names, r.held];
            end
            held_idx = [];
            [pos, names, values] = mojolearn.Model.split_args(args, 'a method');
            for k = 1:numel(names)
                j = find(strcmp(r.alias_from, names{k}), 1);
                if ~isempty(j)
                    names{k} = r.alias_to{j};
                end
            end
            slots = setdiff(r.order, names, 'stable');
            m = min(numel(pos), numel(slots));
            names = [slots(1:m), names];
            values = [pos(1:m), values];
            extra = pos(m + 1:end);
            if ~isempty(extra) && ~any(r.array_variadic)
                error('mojolearn:TypeError', 'this method takes %d positional arguments but %d were given', ...
                      numel(r.order), numel(pos));
            end
            X = [];
            y = [];
            w = [];
            keys = {};
            arrays = {};
            kw = cell(2, 0);
            given = containers.Map('KeyType', 'char', 'ValueType', 'any');
            for k = 1:numel(names)
                given(names{k}) = values{k};
            end
            if isfield(r, 'unused')
                % adapters4 (difference 2): a value given in an unused slot is dropped (Python passes nothing)
                remove(given, intersect(given.keys(), r.unused));
            end
            % (wave 17, matlab.log of box job cpc1-0092: an X the method DECLARES among its arrays (Sequential.train_step /
            % train_steps / evaluate, SplitConformalRegressor.predict_interval, Tree/KernelExplainer.shap_values, SCVI's
            % queries, Conv2d / BatchNorm2d.transform; none ragged) is the array block's entry 'X' in its declared place,
            % as Python and the C runner send it; taken here as the call's X, the core answered "missing 1 required
            % positional argument: 'X'". The loop over the declared arrays below takes it.)
            x_in_block = ~r.ragged && any(strcmp(r.array_names, 'X'));
            if isKey(given, 'X') && ~x_in_block, X = given('X'); remove(given, 'X'); end
            % (lane mlb-fix: y is taken as the call's y after the declared arrays, below: a method whose array is named
            % 'y' (THE LABEL SETS, MultiLabelBinarizer: one block entry 'y' per sample) has its value in the block. Was:
            % taken here first, so the sets went as one y and the block was empty)
            if isKey(given, 'sample_weight'), w = given('sample_weight'); remove(given, 'sample_weight'); end
            % (wave 17: a NUMERIC X of a ragged method is the joined form, the C caller's: the items' bytes or ids back to
            % back, their lengths as y (encode_batch, BpeVocabularyTrainer.train, decode_batch); it goes as the call's X
            % below and the core cuts it by y. Taken as items it was one per element: "give no y", 'X: an array is
            % numeric, logical or a cell of texts'. Items are a cell of texts or of vectors, or a string array.)
            % (wave 27, matlab.log of box job cpc1-0097: a joined X given with its shape stated, mojolearn.Model.shaped's
            % {mojolearn_shaped, data, shape} (the runner states a (1, n) X, as the C caller's rank 2), is the joined
            % form too: it went to the items branch and cellstr refused the struct, "cellstr: argument STRING must be
            % a 2-D character array" (encode_batch, decode_batch, BpeVocabularyTrainer.train: 5 member cases))
            shaped_x = isstruct(X) && isscalar(X) && isfield(X, 'mojolearn_shaped');
            if r.ragged && ~isempty(X) && ~(isnumeric(X) || islogical(X) || shaped_x)
                % thin4-g2 (thin3-core row 31, core/member_call_forms.mojo member_call_ragged): a RAGGED X (lm1 G4) is
                % the array block's entries named 'X', one row vector per item (uint8 bytes, a text's UTF-8 bytes, or
                % ids as MATLAB holds them: lane thin8-g2, capi-root2 g2 #1, the core casts double / int32 ids to int64
                % once and refuses a non-whole one in words; deleted: the int64() conversion here), no y; the core joins
                % them once. (Deleted: the join here and the lengths sent as y.)
                items = X;
                if ~iscell(items), items = cellstr(items); end
                for k = 1:numel(items)
                    if strcmp(r.x_dtype, 'U8')
                        if ischar(items{k}) || mojolearn.Model.is_string(items{k})
                            part = unicode2native(char(items{k}), 'UTF-8');
                        else
                            part = uint8(items{k}(:).');
                        end
                    else
                        part = items{k};
                    end
                    keys{end + 1} = 'X'; %#ok<AGROW>
                    arrays{end + 1} = reshape(part, 1, []); %#ok<AGROW>
                end
                X = [];
            elseif strcmp(r.x_dtype, 'U8') && ~isempty(X) && (ischar(X) || mojolearn.Model.is_string(X))
                X = unicode2native(char(X), 'UTF-8');
            % (lane thin9-g2, core10 item 4; lane w712: ids go as MATLAB holds them, a vector or a matrix of any numeric
            % class: the core reads a matrix's ids in row-major order, casts them to int64 once and refuses a non-whole id
            % in words. Deleted: the int64() copy, and X(:).' here, a copy that gave a matrix's ids column by column)
            elseif isa(X, 'table')
                % (lane forms-c: a fit given eval_set keeps a table X; lane del-g2: for every method, the core refuses)
                X = mojolearn.Model.table_in(X);
            end
            held_owner = [];   % adapters4 (genfix4 G4-2): the model whose held arrays a "held_by" array passes
            owner_flag = [];   % per held_idx entry: true for the owner's array, false for this model's
            added_sizes = {};  % lane w667: the sizes of the arrays a "holds" list adds (none for every other method)
            for a = 1:numel(r.array_names)
                name = r.array_names{a};
                if any(strcmp(held_names, name))
                    for k = 1:numel(obj.Held)
                        keys{end + 1} = name; %#ok<AGROW>
                        arrays{end + 1} = obj.Held{k}; %#ok<AGROW>
                        held_idx(end + 1) = numel(arrays); %#ok<AGROW>
                        owner_flag(end + 1) = false; %#ok<AGROW>
                    end
                    continue;
                end
                if isfield(r, 'held_by_arrays') && any(strcmp(r.held_by_arrays, name))
                    % adapters4 (genfix4 G4-2): the held arrays of the model given as that param (GradScaler's
                    % step(optimizer, ...)), written back into that model after the call; the param itself is still sent
                    % as its handle
                    p = r.held_by_params{strcmp(r.held_by_arrays, name)};
                    if isKey(given, p) && isa(given(p), 'mojolearn.Model')
                        held_owner = given(p);
                        for k = 1:numel(held_owner.Held)
                            keys{end + 1} = name; %#ok<AGROW>
                            arrays{end + 1} = held_owner.Held{k}; %#ok<AGROW>
                            held_idx(end + 1) = numel(arrays); %#ok<AGROW>
                            owner_flag(end + 1) = true; %#ok<AGROW>
                        end
                    end
                    continue;
                end
                v = [];
                if isKey(given, name), v = given(name); remove(given, name); end
                % (wave 23, box job cpc1-0095: a stated-shape array, mojolearn.Model.shaped's {mojolearn_shaped, data,
                % shape}, is ONE array, never a named block's struct of arrays: SplitConformalRegressor's 1-D y_train
                % went as three entries named mojolearn_shaped / data / shape, "mojolearn_shaped must hold numbers")
                named_struct = isstruct(v) && ~isfield(v, 'mojolearn_shaped');
                if r.array_variadic(a) && r.arrays_named && named_struct
                    % audit fix-cpp-args (2026-12-10): a named block's list given as a struct (the conformal
                    % fit_params_arrays = struct('sample_weight', w)) goes under the caller's field names, as R's and
                    % C++'s do; it went whole under the list's own name and the core found no entry by key
                    fns = fieldnames(v);
                    for k = 1:numel(fns)
                        keys{end + 1} = fns{k}; %#ok<AGROW>
                        arrays{end + 1} = mojolearn.Model.rich_array(v.(fns{k}), r.array_dtypes{a}); %#ok<AGROW>
                    end
                    for k = 1:numel(extra)
                        keys{end + 1} = name; %#ok<AGROW>
                        arrays{end + 1} = mojolearn.Model.rich_array(extra{k}, r.array_dtypes{a}); %#ok<AGROW>
                    end
                elseif r.array_variadic(a)
                    items = extra;
                    if iscell(v), items = [v(:).', extra]; elseif ~isempty(v), items = [{v}, extra]; end
                    % lane w667 (task O, the manifest's "holds"): arrays the call ADDS to the held ones (an optimizer's
                    % add_param_group) go as the model's own single copies, come back as the held ones do and are
                    % kept with them after the call (obj.Held below)
                    holds = isfield(r, 'holds') && any(strcmp(r.holds, name));
                    for k = 1:numel(items)
                        keys{end + 1} = name; %#ok<AGROW>
                        if holds
                            c = zeros(1, numel(items{k}), 'single');  % (a new buffer: the core writes it)
                            c(:) = items{k}(:);
                            arrays{end + 1} = c; %#ok<AGROW>
                            held_idx(end + 1) = numel(arrays); %#ok<AGROW>
                            owner_flag(end + 1) = false; %#ok<AGROW>
                            added_sizes{end + 1} = size(items{k}); %#ok<AGROW>
                        else
                            arrays{end + 1} = mojolearn.Model.rich_array(items{k}, r.array_dtypes{a}); %#ok<AGROW>
                        end
                    end
                elseif r.arrays_named && named_struct
                    fns = fieldnames(v);
                    for k = 1:numel(fns)
                        keys{end + 1} = fns{k}; %#ok<AGROW>
                        arrays{end + 1} = mojolearn.Model.rich_array(v.(fns{k}), r.array_dtypes{a}); %#ok<AGROW>
                    end
                elseif iscell(v)
                    % lane wire-gen2 (lack-a2 W10): a tuple keyword ({X_val, y_val}) or a cell of tuples: each array
                    % under the repeated key, in order
                    items = v(:).';
                    if ~isempty(items) && all(cellfun(@iscell, items))
                        items = [items{:}];
                    end
                    for k = 1:numel(items)
                        keys{end + 1} = name; %#ok<AGROW>
                        arrays{end + 1} = mojolearn.Model.array_value(items{k}); %#ok<AGROW>
                    end
                elseif ~isempty(v)
                    keys{end + 1} = name; %#ok<AGROW>
                    arrays{end + 1} = mojolearn.Model.rich_array(v, r.array_dtypes{a}); %#ok<AGROW>
                elseif ~r.array_optional(a) && ~strcmp(name, 'sample_weight') && (~strcmp(name, 'X') || x_in_block)
                    % lane matlab-mojo (fix-cpp-args audit finding, as C++ / Rust / Go / Julia / R): a REQUIRED
                    % declared array not given keeps its slot as the one None form ([]: mojolearn_mex ml_farray_of, no
                    % data, rank 0): the core reads some blocks by POSITION (conformal X_train, y_train,
                    % X_conformalize, y_conformalize), so leaving it out put the next array in its slot, read as the
                    % wrong argument; a None slot is the core's "missing required argument" in its words. (X and
                    % sample_weight go as the call's X and weights, never in the block; an absent OPTIONAL one is still
                    % not given.) Was: left out.
                    keys{end + 1} = name; %#ok<AGROW>
                    arrays{end + 1} = []; %#ok<AGROW>
                end
            end
            % the call's y: what the declared arrays left (lane mlb-fix: moved here from before the block)
            if isKey(given, 'y'), y = given('y'); remove(given, 'y'); end
            rest = given.keys();  % (adapters4: the method form; `keys` is this function's array-name list)
            for k = 1:numel(rest)
                kw(:, end + 1) = {rest{k}; mojolearn.Model.rich_value(given(rest{k}))}; %#ok<AGROW>
            end
            [kk, kv, kt] = mojolearn.Model.keywords(kw, mi);
            flags = 0;
            if (core(1) == mojolearn.Model.OP_FIT || core(1) == mojolearn.Model.OP_PARTIAL_FIT) && core(2) ~= 0
                % (wave 23, box job cpc1-0095: a FIT of the rich form with a fit output, AgglomerativeClustering's
                % fit_predict with its connectivity block, asks its output as the plain fit does, op FIT with the fit
                % output in the flags' query field; it went with flags 0, a plain fit, and answered no labels)
                flags = core(2);
            elseif core(7) >= 0
                flags = core(7) + 1;
            end
            nout = numel(r.out_names);
            kinds = zeros(1, nout);
            for k = 1:nout
                switch r.out_kinds{k}
                    case {'tensor', 'int'}
                        kinds(k) = 1;
                    case 'state'
                        kinds(k) = 3;
                end
            end
            want = any(ismember(r.out_kinds, {'tensors', 'data', 'array'}));
            yrole = 0;  % (a slot the gateway no longer reads: y goes as given, ABI 14)
            if isempty(held_idx)
                [dsts, value, fn, fv, nt, nc] = mojolearn.internal.mojolearn_mex('call_rich', obj.live(), obj.Family, ...
                    core(1), flags, X, y, yrole, w, kk, kv, kt, keys, arrays, kinds, r.out_classes, double(want), ...
                    r.raw_fields);
            else
                % (lane adapt2: the held arrays as the core left them, the model's new held arrays)
                [dsts, value, fn, fv, nt, nc, hv] = mojolearn.internal.mojolearn_mex('call_rich', obj.live(), ...
                    obj.Family, core(1), flags, X, y, yrole, w, kk, kv, kt, keys, arrays, kinds, r.out_classes, ...
                    double(want), r.raw_fields, double(held_idx));
                own = ~logical(owner_flag);
                if any(own)
                    obj.Held = hv(own);  % (lane w667: with the arrays a "holds" list added, after the others)
                    if ~isempty(added_sizes)
                        obj.HeldSizes = [obj.HeldSizes, added_sizes];
                    end
                end
                if ~isempty(held_owner) && any(~own)
                    held_owner.Held = hv(~own);  % (adapters4: the owner's held arrays as the core left them)
                end
            end
            dsts = cellfun(@(v) mojolearn.Model.adopt_field(v), dsts, 'UniformOutput', false);
            fv = cellfun(@(v) mojolearn.Model.adopt_field(v), fv, 'UniformOutput', false);
            mojolearn.internal.ml_warn(nt, nc);
            outs = {};
            for k = 1:nout
                kind = r.out_kinds{k};
                name = r.out_names{k};
                j = find(strcmp(fn, name), 1);
                switch kind
                    case 'tensor'
                        v = mojolearn.Tensor(obj, dsts{k});
                    case 'int'
                        v = dsts{k};
                    case 'state'
                        v = dsts{k};
                    case 'tensors'
                        v = {};
                        if ~isempty(j)
                            ids = int64(fv{j});
                            v = arrayfun(@(id) mojolearn.Tensor(obj, id), ids(:), 'UniformOutput', false);
                        end
                    case 'scalar'
                        v = value;
                    case {'self', 'none'}
                        continue;
                    otherwise
                        v = [];
                        if ~isempty(j)
                            v = fv{j};
                        elseif strcmp(kind, 'array')
                            % (wave 27: the method's one form output, matlab_template.py `rich_info`, that the RESULT
                            % does not hold is no output, as R's `.ml_call_rich` drops it: the model of a fit, else [],
                            % below)
                            continue;
                        end
                end
                outs{end + 1} = v; %#ok<AGROW>
            end
            if core(1) == mojolearn.Model.OP_FIT || core(1) == mojolearn.Model.OP_PARTIAL_FIT
                obj.IsFitted = true;  % (lane wire-gen2: a fit through the array block, lack-a2 W10)
            end
            if isempty(outs)
                if any(strcmp(r.out_kinds, 'self')) || core(1) == mojolearn.Model.OP_FIT || ...
                        core(1) == mojolearn.Model.OP_PARTIAL_FIT
                    outs = {obj};
                else
                    outs = {[]};
                end
            end
            n = max(nargout, 1);
            varargout = [outs, cell(1, max(0, n - numel(outs)))];
            varargout = varargout(1:n);
        end

        function varargout = call_named(obj, core, mi, o, X, y, w, kw)
            c = mojolearn.Model.consts();
            names_call = strcmp(mi.call, 'names');
            % (op NAMES: input_features is a list of texts, one name included: the core makes one char an untyped list of
            % one by the parameter's type, core-forms B5; deleted: its 'texts|None' type set here, lane adopt-r-matlab)
            [kk, kv, kt] = mojolearn.Model.keywords(kw, mi);
            form = core(4);
            flags = 0;
            if core(7) >= 0
                flags = core(7) + 1;
            end
            result = form == c.outputs.result || any(strcmp(mi.call, {'result', 'names'}));
            n_dst = 0;
            dtypes = [];
            ranks = [];
            if ~result && form == c.outputs.rows
                n_dst = min(max(numel(o.names), 1), 2);
                dtypes = -ones(1, n_dst);
                ranks = 2 * ones(1, n_dst);
                if n_dst > 1
                    dtypes(2) = o.dtypes(2);
                end
                for k = 1:min(n_dst, numel(o.ranks))
                    if o.ranks(k) == 1
                        ranks(k) = 1;
                    end
                end
            end
            op = core(1);
            if names_call
                op = mojolearn.Model.OP_NAMES;
            end
            % (want_result: 1 the RESULT kept; wave 32: no 2, the 'xform' mark: every described X is in X's terms)
            % (lane adopt-r-matlab, core-forms B3: 4 added for a grid candidate's values, the method data's 'grid': its
            % nested estimators are the handles given)
            grid = isfield(mi, 'grid');
            [outs, value, fn, fv, nt, nc, meta] = mojolearn.internal.mojolearn_mex('call_named', obj.live(), obj.Family, ...
                                                          op, flags, X, y, w, kk, kv, kt, n_dst, dtypes, ranks, ...
                                                          double(result) + 4 * grid);
            % new states adopted FIRST, then the warnings (a warning the caller made an error must not leave states
            % nothing owns; audit-matlab)
            fv = cellfun(@(v) mojolearn.Model.adopt_field(v), fv, 'UniformOutput', false);
            mojolearn.internal.ml_warn(nt, nc);
            n = max(nargout, 1);
            if grid
                % lane adopt-r-matlab (core-forms B3, A PUBLIC CHANGE: matlab/README.md): ParameterGrid /
                % ParameterSampler's candidate is its VALUES, a struct of parameter -> value ("one", get_item), or a cell
                % of them ("list"), as Python's ParameterGrid[i]; a nested estimator the model given (`answer_value`).
                % Was the positions of each value in its candidate list, the core's "choices".
                if strcmp(mi.grid, 'one')
                    meta.ml_form(1) = 1;  % (a mapping by name, of one parameter too)
                    v = mojolearn.Model.read_result(fn, fv, meta);
                    f = fieldnames(v);
                    for k = 1:numel(f), v.(f{k}) = obj.answer_value(v.(f{k})); end
                else
                    v = mojolearn.Model.read_result(fn, fv, meta);
                    for j = 1:numel(v)
                        f = fieldnames(v{j});
                        for k = 1:numel(f), v{j}.(f{k}) = obj.answer_value(v{j}.(f{k})); end
                    end
                end
                varargout = [{v}, cell(1, n - 1)];
                return;
            end
            if names_call
                j = find(strcmp(fn, 'names'), 1);
                v = {};
                if ~isempty(j)
                    v = fv{j};
                end
                varargout = [{v}, cell(1, n - 1)];
                return;
            end
            if result
                varargout = mojolearn.Model.result_value(fn, fv, mi, n, meta);
                return;
            end
            if form ~= c.outputs.rows
                varargout = [{value}, cell(1, n - 1)];
                return;
            end
            if isempty(outs) && ~isempty(fv)
                % (ABI 14: an output the core presents in a RESULT, TEXT labels, no dst; ABI 15, lane adapters-thin K2:
                % THE LIST FORM, a cell row of one matrix per output, read by the one nested reader)
                one = mojolearn.Model.list_or_value(mojolearn.Model.read_result(fn, fv, meta));
                if iscell(one) && ~iscellstr(one)
                    varargout = [{one}, cell(1, n - 1)];
                    return;
                end
                outs = {one};
            end
            varargout = [outs, cell(1, max(n - numel(outs), 0))];
        end

        % (thin4-g2, row 29: `map_output` and the LabelForm it read are deleted: a classifier's predictions are the core's
        % labels themselves in every form, a fit on logical labels answering MATLAB's logical (the gateway's logical y
        % goes as MOJOLEARN_DTYPE_BOOL and a BOOL answer is written into a logical array). Last at f1322d801b.)

        function v = present_value(obj, name, s, param, ragged)
            % lane adopt-r-matlab (core-forms B1): an attribute's answer as the core assembles it (the gateway's
            % 'present', mojolearn_estimator_present: ONE core call) in MATLAB's form: an answer of states as models
            % (`present_models`), any other by the one nested reader, a nested estimator the model given
            % (`answer_value`); the construction's value (`param`) the field named as the attribute; a text a char row (the
            % core answers it as one TEXT); a list of byte strings (`ragged`) a column cell.
            % (mode: 1 the construction's value, whose nested estimators are the handles given; 2 byte strings, uint8;
            % every other answer's estimators NEW states the gateway holds and Model adopts)
            [r, nt, nc] = mojolearn.internal.mojolearn_mex('present', obj.live(), name, double(param) + 2 * double(ragged));
            if isstruct(r) && isfield(r, 'ml_states')
                v = obj.present_models(r);
                % (the RESULT's warnings, as Python raises them, after every state is adopted)
                mojolearn.internal.ml_warn(nt, nc);
                return;
            end
            mojolearn.internal.ml_warn(nt, nc);
            v = mojolearn.Model.read_result(r.names, r.values, r);
            f = mojolearn.Model.field_name(name);
            if param && isstruct(v) && isscalar(v) && isequal(fieldnames(v), {f})
                v = v.(f);
            elseif isstruct(v) && isscalar(v) && ~param && ~any(strcmp(s.compose_names, name))
                % (a meta-estimator's RESULT attribute of the attribute's own field, as the old reading answered it)
                if numel(fieldnames(v)) == 1 || isfield(v, f)
                    if isfield(v, f), v = v.(f); else, g = fieldnames(v); v = v.(g{1}); end
                end
            end
            v = obj.answer_value(v);
            if ragged && iscell(v)
                v = v(:);
            end
        end

        function v = present_models(obj, r)
            % An answer of NEW states ('present': {ml_states, families, classes, ml_names, ml_listed}) as models that own
            % them, adopted at once: one model, a column cell of them where the core presents a list, or (named states:
            % the keys the core names, SurvivalX's fitters_ by causes_) a containers.Map from the keys (double
            % where the core answers numbers, char where it answers texts) to the models. (Deleted: `attribute_models` and
            % `keyed_map`, its two reads.)
            n = numel(r.ml_states);
            models = cell(n, 1);
            for k = 1:n
                models{k} = mojolearn.Model.adopt(r.ml_states(k), r.families(k), r.classes{k}, true);
            end
            if ~isempty(r.ml_names)
                keys = r.ml_names(:)';
                if isnumeric(keys)  % (the core states numeric keys as numbers; texts stay texts)
                    v = containers.Map('KeyType', 'double', 'ValueType', 'any');
                    for k = 1:min(n, numel(keys)), v(double(keys(k))) = models{k}; end
                else
                    v = containers.Map('KeyType', 'char', 'ValueType', 'any');
                    for k = 1:min(n, numel(keys)), v(keys{k}) = models{k}; end
                end
            elseif n == 1 && ~r.ml_listed
                v = models{1};
            else
                v = models;
            end
        end

        function v = answer_value(obj, v)
            % lane adopt-r-matlab (core-forms B1 / B3 / B4): a value of the core's answer in MATLAB's form, as
            % 'get_param' gave it: a nested estimator ({ml_estimator}: the handle given) the model given at
            % construction, a list of them a column cell ({name, model} rows when named: the core's (name, handle)
            % TUPLEs), date-times a datetime; every other value as read (`param_value`).
            if iscell(v) && ~isempty(v) && ~iscellstr(v)
                v = cellfun(@(e) obj.answer_value(e), v, 'UniformOutput', false);
                one = @(e) isa(e, 'mojolearn.Model') || (ischar(e) && any(strcmp(e, {'drop', 'passthrough'})));
                if all(cellfun(one, v))
                    v = v(:);
                elseif all(cellfun(@(e) iscell(e) && numel(e) == 2 && ischar(e{1}) && one(e{2}), v))
                    v = vertcat(v{:});
                end
                return;
            end
            v = obj.param_value(v);
        end

        % (Deleted, lane adopt-r-matlab (core-forms B2): `result_object`, a fit's Python result object made of one
        % attribute read per field after the fit: the core answers it in the fit's RESULT, `fit_method`.)

        function v = param_value(obj, v)
            % A parameter as the gateway read it, in MATLAB's form: a nested estimator as the model given at
            % construction (matched by its handle), a list of them as a cell ({name, model} rows when named), a dict
            % as a struct.
            if iscell(v) && ~iscellstr(v)
                % lane thin8-g2 (core8 g2 #6): a nested value's list (the gateway's `ml_tree_out`): each item read so
                v = cellfun(@(e) obj.param_value(e), v, 'UniformOutput', false);
                return;
            end
            if ~isstruct(v)
                return;
            end
            if isfield(v, 'ml_tree_keys')
                % lane thin8-g2 (core8 g2 #6): a nested value's dict (a param_grid's, as the core holds it): a struct of
                % its keys' field names (a key that is no name kept as {key, value} rows), each value read so
                keys = v.ml_tree_keys;
                vals = cellfun(@(e) obj.param_value(e), v.ml_tree_values, 'UniformOutput', false);
                if all(cellfun(@ischar, keys))
                    s = struct();
                    for k = 1:numel(keys)  % driver-loop: over the dict's entries
                        s.(mojolearn.Model.field_name(keys{k})) = vals{k};
                    end
                    v = s;
                else
                    v = [keys(:), vals(:)];
                end
                return;
            end
            if isfield(v, 'ml_estimator')
                v = obj.nested_model(v.ml_estimator);
            elseif isfield(v, 'ml_datetime_ns')
                % ABI 15 (lane forms-b): date-times the core converted to MATLAB's tick (int64 nanoseconds from
                % 1970-01-01, mojolearn_estimator_get_param_times), wrapped as a datetime (NaT for the core's NaT);
                % Octave, which has no datetime, keeps the int64 ticks
                v = mojolearn.Model.datetimes(v.ml_datetime_ns);
            elseif isfield(v, 'ml_estimators')
                items = arrayfun(@(h) obj.nested_model(h), v.ml_estimators, 'UniformOutput', false);
                if ~isempty(v.ml_names)
                    v = [v.ml_names(:), items(:)];
                else
                    v = items(:);
                end
            end
            % (lane thin8-g2, core9 item 4: a DICT arrives as a TREE dict, {ml_tree_keys, ml_tree_values} above; deleted:
            % the {ml_dict_keys, values} reading)
        end

        function m = nested_model(obj, h)
            % The model of handle h among the values given at construction (a nested estimator), else h itself.
            m = h;
            words = mojolearn.Model.consts().list_words;
            if h == words.drop
                m = 'drop';
                return;
            elseif h == words.passthrough
                m = 'passthrough';
                return;
            end
            for k = 1:size(obj.Params, 2)
                v = obj.Params{2, k};
                if ~iscell(v)
                    v = {v};
                end
                for i = 1:numel(v)
                    e = v{i};
                    if iscell(e) && numel(e) == 2
                        e = e{2};
                    end
                    if isa(e, 'mojolearn.Model') && e.Handle == h
                        m = e;
                        return;
                    end
                end
            end
        end
    end
end
