function status = xlang_paper(algo, in_dir, out_dir, n_train, n_test, d)
% SPDX-License-Identifier: Apache-2.0
%
% XLANG_PAPER  The paper's cross-language experiment, the MATLAB program (experiments/paper/cross_language/README.md),
% through the MATLAB adapter (matlab/mojolearn, copied and its MEX built by the entry script). Run under GNU Octave
% where MATLAB is not installed; the entry script's toolchain column names which. It only calls: one estimator with
% the experiment's settings (integers as int32, which the adapter sends as integers; floats as doubles), fit on the
% input files (X a single matrix: the row-major file read and transposed into MATLAB's column-major rows x
% features; the labels an int32 column), predict or predict_proba as the adapter returns it (single for float32,
% double for float64, int32 for int32), and the fitted-state digest (fitted_digest).
%
%     status = xlang_paper('kmeans' | 'random_forest' | 'gradient_boosting' | 'mlp', in_dir, out_dir, n_train, ...
%                          n_test, features)
%
% Writes <out_dir>/<algo>.state, .pred (row-major bytes), .meta (dtype and shape), .settings; returns 1 after printing
% an "XLANG_PAPER error:" line on any error.
status = 1;
try
    X = read_rows(fullfile(in_dir, 'X_train.f32'), n_train, d);
    y = read_words(fullfile(in_dir, 'y_train.i32'), 'int32', n_train);
    Xt = read_rows(fullfile(in_dir, 'X_test.f32'), n_test, d);
    switch algo
        case 'kmeans'
            settings = ['KMeans n_clusters=3 init=k-means++ n_init=1 max_iter=50 tol=0.0001 random_state=7 ' ...
                        'metric=euclidean oversampling_factor=2.0 numeric_mode=identical device=cpu | ' ...
                        'fit(X_train) | predict(X_test)'];
            m = mojolearn.KMeans('n_clusters', int32(3), 'init', 'k-means++', 'n_init', int32(1), ...
                                 'max_iter', int32(50), 'tol', 0.0001, 'random_state', int32(7), ...
                                 'metric', 'euclidean', 'oversampling_factor', 2.0, ...
                                 'numeric_mode', 'identical', 'device', 'cpu');
            m.fit(X);
            pred = m.predict(Xt);
        case 'random_forest'
            settings = ['RandomForestClassifier n_estimators=8 criterion=gini max_depth=6 min_samples_split=2 ' ...
                        'min_samples_leaf=1 min_weight_fraction_leaf=0.0 max_features=sqrt ' ...
                        'min_impurity_decrease=0.0 bootstrap=True random_state=11 ccp_alpha=0.0 n_bins=128 ' ...
                        'numeric_mode=identical device=cpu | fit(X_train, y_train) | predict_proba(X_test)'];
            m = mojolearn.RandomForestClassifier('n_estimators', int32(8), 'criterion', 'gini', ...
                                                 'max_depth', int32(6), 'min_samples_split', int32(2), ...
                                                 'min_samples_leaf', int32(1), 'min_weight_fraction_leaf', 0.0, ...
                                                 'max_features', 'sqrt', 'min_impurity_decrease', 0.0, ...
                                                 'bootstrap', true, 'random_state', int32(11), 'ccp_alpha', 0.0, ...
                                                 'n_bins', int32(128), 'numeric_mode', 'identical', ...
                                                 'device', 'cpu');
            m.fit(X, y);
            pred = m.predict_proba(Xt);
        case 'gradient_boosting'
            settings = ['GradientBoostingClassifier n_estimators=16 max_depth=4 learning_rate=0.1 ' ...
                        'l2_leaf_reg=3.0 border_count=32 random_state=5 bootstrap_type=Bernoulli subsample=0.8 ' ...
                        'leaf_estimation_method=Newton leaf_estimation_iterations=1 grow_policy=SymmetricTree ' ...
                        'boosting_type=Plain score_function=Cosine random_strength=1.0 min_data_in_leaf=1 ' ...
                        'feature_border_type=GreedyLogSum nan_mode=Min feature_fraction=1.0 ' ...
                        'boost_from_average=False numeric_mode=identical device=cpu | fit(X_train, y_train) | ' ...
                        'predict_proba(X_test)'];
            m = mojolearn.GradientBoostingClassifier('n_estimators', int32(16), 'max_depth', int32(4), ...
                                                     'learning_rate', 0.1, 'l2_leaf_reg', 3.0, ...
                                                     'border_count', int32(32), 'random_state', int32(5), ...
                                                     'bootstrap_type', 'Bernoulli', 'subsample', 0.8, ...
                                                     'leaf_estimation_method', 'Newton', ...
                                                     'leaf_estimation_iterations', int32(1), ...
                                                     'grow_policy', 'SymmetricTree', 'boosting_type', 'Plain', ...
                                                     'score_function', 'Cosine', 'random_strength', 1.0, ...
                                                     'min_data_in_leaf', int32(1), ...
                                                     'feature_border_type', 'GreedyLogSum', 'nan_mode', 'Min', ...
                                                     'feature_fraction', 1.0, 'boost_from_average', false, ...
                                                     'numeric_mode', 'identical', 'device', 'cpu');
            m.fit(X, y);
            pred = m.predict_proba(Xt);
        case 'mlp'
            settings = ['MLPClassifier hidden_layer_sizes=16 activation=relu solver=adam alpha=0.0001 ' ...
                        'batch_size=32 learning_rate=constant learning_rate_init=0.001 max_iter=20 shuffle=True ' ...
                        'random_state=3 tol=0.0001 beta_1=0.9 beta_2=0.999 epsilon=1e-08 n_iter_no_change=10 ' ...
                        'numeric_mode=identical device=cpu | fit(X_train, y_train) | predict_proba(X_test)'];
            m = mojolearn.MLPClassifier('hidden_layer_sizes', int32(16), 'activation', 'relu', 'solver', 'adam', ...
                                        'alpha', 0.0001, 'batch_size', int32(32), 'learning_rate', 'constant', ...
                                        'learning_rate_init', 0.001, 'max_iter', int32(20), 'shuffle', true, ...
                                        'random_state', int32(3), 'tol', 0.0001, 'beta_1', 0.9, 'beta_2', 0.999, ...
                                        'epsilon', 1e-08, 'n_iter_no_change', int32(10), ...
                                        'numeric_mode', 'identical', 'device', 'cpu');
            m.fit(X, y);
            pred = m.predict_proba(Xt);
        otherwise
            error('xlang_paper:algo', 'unknown algorithm %s', algo);
    end
    digest = m.fitted_digest();
    write_result(out_dir, algo, pred, digest, settings);
    status = 0;
catch err
    fprintf('XLANG_PAPER error: %s\n', err.message);
end
end

function v = read_words(path, precision, count)
% count elements of a little-endian file, in their own class (no conversion: 'single=>single', 'int32=>int32')
fid = fopen(path, 'r', 'ieee-le');
if fid < 0
    error('xlang_paper:read', 'cannot open %s', path);
end
v = fread(fid, count, [precision '=>' precision]);
extra = fread(fid, 1, 'uint8');
fclose(fid);
if numel(v) ~= count || ~isempty(extra)
    error('xlang_paper:read', '%s does not hold %d %s values', path, count, precision);
end
end

function X = read_rows(path, rows, cols)
% rows x features from the row-major file: read as cols x rows, then transposed
X = reshape(read_words(path, 'single', rows * cols), cols, rows).';
end

function write_result(out_dir, algo, pred, digest, settings)
names = struct('single', 'F32', 'double', 'F64', 'int32', 'I32', 'int64', 'I64');
cls = class(pred);
if ~isfield(names, cls)
    error('xlang_paper:dtype', 'the prediction is of class %s', cls);
end
if isvector(pred)
    words = pred(:);
    shape = sprintf('%d', numel(pred));
else
    words = reshape(pred.', [], 1);  % row-major: the rows one after the other (MATLAB holds column-major)
    shape = sprintf('%dx%d', size(pred, 1), size(pred, 2));
end
fid = fopen(fullfile(out_dir, [algo '.pred']), 'w', 'ieee-le');
fwrite(fid, words, cls);  % the elements in their own class: no conversion
fclose(fid);
write_text(fullfile(out_dir, [algo '.meta']), sprintf('dtype=%s\nshape=%s\n', names.(cls), shape));
write_text(fullfile(out_dir, [algo '.state']), char(digest));
write_text(fullfile(out_dir, [algo '.settings']), settings);
fprintf('XLANG_PAPER matlab %s: state %s, %s %s\n', algo, char(digest), names.(cls), shape);
end

function write_text(path, text)
fid = fopen(path, 'w');
fwrite(fid, text, 'char');
fclose(fid);
end
