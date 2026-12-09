function rc = run_tests(varargin)
%RUN_TESTS  The MATLAB adapter's tests: the hand-written runtime tests, then the generated conformance replays.
%
%   rc = run_tests()                    every test; rc 0 when none failed, else 1
%   rc = run_tests('--shard', 'i/n')    shard i of n (1-based): the conformance cases and the function entries whose
%                                       index is i modulo n; the runtime tests run in shard 1 only
%
%   One summary line: "MATLAB tests: passed N failed M skipped K"; each failure and skip on its own line before it.
%   Run it with the library the MEX was built against (build_mojolearn), from the repository root:
%       octave --no-gui --eval "addpath('matlab/mojolearn/tests'); exit(run_tests())"
%       matlab -batch "addpath('matlab/mojolearn/tests'); exit(run_tests())"
%
%   PARALLEL PLAN: every conformance case (an estimator's) and every function entry is independent of the others
%   (each makes its own models), so the orchestrator splits them across processes, one per core, with --shard i/n
%   (for example n = the host's cores, capped by MOJOLEARN_TEST_WORKERS on the laptop); within one process a case is a
%   few small fits, serial by nature. The shards' summary lines add up.
%
%   Replays src/capi/tests/conformance.cases, the one case file every language reads (lane adapters-thin, Layer 3;
%   tools/ops/conformance_cases.py writes it; MOJOLEARN_CASES names another, the sabotage copy), read by the small
%   parser at the end of this file; this runner's skip rules are its own table (case_*: the rules matlab_template.py
%   applied before). The counts are printed ("cases <kind> <n>", "skipped <n>") and checked against the file's header.
%   The member cases (record kind M) are replayed last by the member case interpreter (replay_members; the reference
%   src/capi/tests/member_cases_run.h); a record kind this runner does not know is an error naming it.

here = fileparts(mfilename('fullpath'));
addpath(fileparts(here));  % matlab/mojolearn: +mojolearn and build_mojolearn
shard = 1;
nshard = 1;
k = find(strcmp(varargin, '--shard'), 1);
if ~isempty(k) && k < numel(varargin)
    parts = sscanf(varargin{k + 1}, '%d/%d');
    if numel(parts) ~= 2 || parts(1) < 1 || parts(1) > parts(2)
        error('mojolearn_test:usage', 'run_tests: --shard i/n with 1 <= i <= n');
    end
    shard = parts(1);
    nshard = parts(2);
end
T = struct('passed', 0, 'failed', 0, 'skipped', 0);
saved = warning();
cleanup = onCleanup(@() warning(saved));
% the core's warnings (a small fixture warns as Python does: Nystroem's n_components > n_samples) are not test output
for w = {'UserWarning', 'RuntimeWarning', 'UndefinedMetricWarning', 'DataConversionWarning', 'DeprecationWarning', ...
         'ComplexWarning', 'NumericProfileSpeedWarning', 'FitFailedWarning', 'Warning'}
    warning('off', ['mojolearn:' w{1}]);
end
column = struct('device', 'cpu', 'vendor', 'cpu', 'numeric_mode', 'identical');
try
    mojolearn.Model.gateway('loaded');  % the MEX is built (it makes no core call)
catch
    build_mojolearn();                  % the first run builds it (build_mojolearn: the environment's directories)
    rehash;
end
try
    column = mojolearn.Model.column();
    fprintf('MATLAB tests: library %s (%s, %s, %s), shard %d/%d\n', column.library, column.device, column.vendor, ...
            column.numeric_mode, shard, nshard);
catch err
    fprintf('FAIL load: %s\n', err.message);
    T.failed = T.failed + 1;
    fprintf('MATLAB tests: passed %d failed %d skipped %d\n', T.passed, T.failed, T.skipped);
    rc = 1;
    return;
end
if shard == 1
    T = runtime_tests(T);
end
T = replay_estimators(T, shard, nshard, column);
T = replay_functions(T, shard, nshard);
T = replay_members(T, shard, nshard, column);
fprintf('MATLAB tests: passed %d failed %d skipped %d\n', T.passed, T.failed, T.skipped);
rc = double(T.failed > 0);
end

% ---- the harness

function T = run_one(T, name, fn)
% One test: fn() raises on a failure (or mojolearn_test:skip to skip).
try
    fn();
    T.passed = T.passed + 1;
catch err
    if strcmp(err.identifier, 'mojolearn_test:skip')
        T.skipped = T.skipped + 1;
        fprintf('SKIP %s: %s\n', name, err.message);
    else
        T.failed = T.failed + 1;
        fprintf('FAIL %s: %s\n', name, one_line(err.message));
    end
end
end

function t = one_line(t)
t = strrep(strrep(t, sprintf('\n'), ' '), sprintf('\r'), ' ');
end

function skip(fmt, varargin)
error('mojolearn_test:skip', fmt, varargin{:});
end

function check(cond, fmt, varargin)
if ~cond
    error('mojolearn_test:fail', fmt, varargin{:});
end
end

function err = expect_error(fn, text)
% fn() must raise an error whose message holds `text` (a fixed substring, as testthat's fixed = TRUE).
try
    fn();
catch err
    if ~isempty(text) && isempty(strfind(err.message, text))
        error('mojolearn_test:fail', 'expected an error holding "%s", got "%s"', text, one_line(err.message));
    end
    return;
end
error('mojolearn_test:fail', 'expected an error holding "%s", and the call succeeded', text);
end

function v = swallow(fn)
% fn()'s value (a call whose own check is that it does not raise)
v = fn();
end

% ---- the runtime tests (hand-written: the gateway's duties)

function T = runtime_tests(T)
T = run_one(T, 'runtime: the helpers resolve by their full names in +mojolearn/+internal', @test_internal_helpers);
T = run_one(T, 'runtime: a library of another C API version is refused at load', @test_wrong_abi);
T = run_one(T, 'runtime: classes of another schema are refused at load', @test_wrong_schema);
T = run_one(T, 'runtime: the core''s error text and its class word as the identifier', @test_error_text);
T = run_one(T, 'runtime: the core state is freed once', @test_free_once);
T = run_one(T, 'runtime: a single and a double input', @test_single_double);
T = run_one(T, 'runtime: transposed, reordered and integer inputs', @test_layouts);
T = run_one(T, 'runtime: an empty input is refused', @test_empty_input);
T = run_one(T, 'runtime: text labels in, text labels out', @test_text_labels);
T = run_one(T, 'runtime: model files, clone, parameters', @test_files_params);
T = run_one(T, 'runtime: a model saved to a MAT file has no native state', @test_mat_file);
T = run_one(T, 'runtime: the second wave''s forms (tuple texts, digest, held arrays, class constant)', @test_second_wave);
T = run_one(T, 'runtime: containers, explicit folds, record parts (lane forms-b)', @test_forms_b);
T = run_one(T, 'runtime: a table X laid out as the header says (lane forms-c)', @test_table_x);
T = run_one(T, 'runtime: the warning classes of every notice category (lane forms-c)', @test_notice_words);
T = run_one(T, 'runtime: a split method answers one matrix per output (lane adapter-split-key)', @test_split_outputs);
end

% lane adapter-split-key: a fit on rows x outputs labels answers a split method (the manifest's split_by_attribute) as
% a cell of one (n, k_j) matrix per output, k_j the core's counts; one output answers the whole (n, k) matrix
function test_split_outputs()
c = conformance_cases();
if ~isfield(c, 'split_cases') || isempty(c.split_cases)
    skip('no split case in the case file');
end
for i = 1:numel(c.split_cases)
    s = c.split_cases{i};
    X = reshape(s.x, s.cols, s.rows).';
    Y = reshape(s.y, s.outputs, s.rows).';
    args = {};
    if isfield(s, 'nested') && ~isempty(s.nested)
        % lane fault-arms (2026-12-09): a META made from a nested base (MultiOutputClassifier('estimator', ...)): the
        % base made with its defaults and handed over (the core clones it at construction)
        args = {s.nested_param, mojolearn.Model.make(s.nested, {})};
    end
    m = mojolearn.Model.make(s.estimator, args);
    m.fit(X, Y);
    parts = m.apply(s.method, X);
    check(iscell(parts) && numel(parts) == s.outputs, '%s.%s: %d parts, want %d', s.estimator, s.method, ...
          numel(parts), s.outputs);
    for j = 1:numel(parts)
        check(isequal(size(parts{j}), [s.rows, s.counts(j)]), '%s.%s part %d is %s, want %d x %d', s.estimator, ...
              s.method, j, mat2str(size(parts{j})), s.rows, s.counts(j));
    end
    if isfield(s, 'whole') && ~s.whole
        continue;  % a META fits a 2-D label matrix only: no one-output answer to compare
    end
    one = mojolearn.Model.make(s.estimator, {});
    one.fit(X, Y(:, 1));
    whole = one.apply(s.method, X);
    check(~iscell(whole) && isequal(size(whole), [s.rows, s.counts(1)]), '%s.%s of one output is not one matrix', ...
          s.estimator, s.method);
end
end

% lane forms-c: THE TABLE X as the gateway lays it out (capi/mojolearn_core.h "A TABLE X"), read back without a core
% call ('table_describe'): numbers lent as one NUMBERS piece per column in their class's dtype, text cells as one CELLS
% piece (tags, words, offsets, UTF-8 back to back), a string variable's <missing> as NONE, a categorical as one CODES
% piece (uint32 codes counting from 1, 0 undefined, MOJOLEARN_COLUMN_ONE_BASED) whose categories are a CELLS piece
function test_table_x()
if ~(exist('table', 'class') || exist('table', 'file')) || ~(exist('categorical', 'class') || exist('categorical', 'file'))
    skip('this interpreter has no table or categorical (Octave): the table X is MATLAB''s');
end
s = string({'u'; 'v'; 'w'});
s(2) = missing;
T = table([1.5; 2.5; 3.5], {'red'; []; 5}, categorical({'b'; ''; 'a'}), int32([7 8; 9 10; 11 12]), ...
          [true; false; true], s, 'VariableNames', {'x', 'colour', 'kind', 'pair', 'flag', 'name'});
t = mojolearn.Model.table_in(T);
check(isstruct(t) && t.mojolearn_table && t.rows == 3, 'table_in makes the gateway''s table struct');
d = mojolearn.internal.mojolearn_mex('table_describe', t);
check(d.rows == 3 && d.cols == 7 && numel(d.pieces) == 7, 'rows 3, cols 7 (a two-column variable is two), 7 pieces');
NUMBERS = 1; CELLS = 2; CODES = 5;
p = d.pieces;
check(p{1}.kind == NUMBERS && p{1}.feature == 0 && p{1}.dtype == 1 && p{1}.extent == 3, 'a double column: F64 numbers');
c = p{2};
check(c.kind == CELLS && c.feature == 1 && c.rows == 3, 'a cell column: one CELLS piece');
check(isequal(c.tags, uint8([3; 0; 2])), 'tags TEXT, NONE, REAL: %s', mat2str(c.tags));
check(isequal(c.offsets, int64([0; 3; 3; 3])) && isequal(char(c.text), 'red'), 'offsets and the UTF-8 text');
check(typecast(c.words(3), 'double') == 5, 'a real cell''s float64 bits in its word');
k = p{3};
check(k.kind == CODES && k.feature == 2 && k.flags == 1 && k.count == 1 && k.dtype == 9 && k.extent == 3, ...
      'a categorical: one CODES piece, uint32 codes, MOJOLEARN_COLUMN_ONE_BASED, one category piece');
check(isequal(t.vars{3}, uint32([2; 0; 1])), 'MATLAB''s codes from 1, 0 for <undefined>: %s', mat2str(t.vars{3}));
check(k.categories.kind == CELLS && k.categories.rows == 2 && isequal(k.categories.tags, uint8([3; 3])) && ...
      isequal(char(k.categories.text), 'ab') && isequal(k.categories.offsets, int64([0; 1; 2])), ...
      'its categories in code order as text cells');
check(p{4}.kind == NUMBERS && p{4}.feature == 3 && p{4}.dtype == 2 && p{5}.feature == 4 && p{5}.dtype == 2, ...
      'an int32 variable of two columns: two I32 pieces');
check(p{6}.kind == NUMBERS && p{6}.feature == 5 && p{6}.dtype == 16, 'a logical column: BOOL numbers');
n = p{7};
check(n.kind == CELLS && n.feature == 6 && isequal(n.tags, uint8([3; 0; 3])) && isequal(char(n.text), 'uw'), ...
      'a string column: text cells, <missing> NONE');
% a struct that is not table_in's is refused in the gateway's words
expect_error(@() mojolearn.internal.mojolearn_mex('table_describe', struct('mojolearn_table', true)), 'table');
end

% lane forms-c (capi/mojolearn_estimators.h MOJOLEARN_NOTICE_CATEGORY_* 1 .. 8): each category is raised with its
% Python warning class as the identifier
function test_notice_words()
words = {'UserWarning', 'RuntimeWarning', 'UndefinedMetricWarning', 'DataConversionWarning', 'DeprecationWarning', ...
         'ComplexWarning', 'NumericProfileSpeedWarning', 'FitFailedWarning'};
for k = 1:numel(words)
    id = ['mojolearn:' words{k}];
    warning('error', id);  % (the warning raised as an error of its identifier, read below; off again after)
    got = '';
    try
        mojolearn.Model.warn({sprintf('notice %d', k)}, k);
    catch err
        got = err.identifier;
    end
    warning('off', id);
    check(strcmp(got, id), 'category %d is %s (got %s)', k, id, got);
end
end

% lane forms-b: the plan's containers (cell rows, rows, a Map, a sparse record, a cut output), explicit folds laid out as
% THE FOLDS WORDS, a cv of folds through a real function call, a record argument sent as its parts
function test_forms_b()
% (thin6-g2: a method's / function's output container is the core's nested RESULT, read by read_result below; the one
% container MATLAB builds is a keyed state attribute's map)
m = mojolearn.Model.keyed_map({'a'; 'b'}, [2; 7]);
check(isa(m, 'containers.Map') && strcmp(m(7), 'b'), 'a keyed state attribute: a Map from the keys read');
check(isequal(mojolearn.Model.keyed_map([], [2; 7]), []), 'None stays []');
% THE ONE NESTED RESULT READER (lane adapters-thin K1): VALUE the one field; a tuple "0", "1" under a root TUPLE a cell
% row; rows "<i>.<j>" a cell of cell rows; dotted names nested; CSR a sparse matrix
check(isequal(mojolearn.Model.read_result({'a'}, {5}, struct('ml_form', [0 0])), 5), 'VALUE: the one field');
meta = struct('ml_form', [1 1], 'nesting', {{''}}, 'nesting_forms', 2, 'nesting_counts', 2);
v = mojolearn.Model.read_result({'0', '1'}, {int64(3), 12.5}, meta);
check(iscell(v) && numel(v) == 2 && v{1} == 3 && v{2} == 12.5, 'a tuple RESULT is a cell row');
meta = struct('ml_form', [1 1], 'nesting', {{'', '0', '1'}}, 'nesting_forms', [1 2 2], 'nesting_counts', [2 2 2]);
v = mojolearn.Model.read_result({'0.0', '0.1', '1.0', '1.1'}, {1, 2, 3, 4}, meta);
check(iscell(v) && numel(v) == 2 && isequal(v{2}, {3, 4}), 'rows of a RESULT: a cell of cell rows');
v = mojolearn.Model.read_result({'a.b', 'c'}, {1, 2}, struct('ml_form', [1 0]));
check(isstruct(v) && v.a.b == 1 && v.c == 2, 'dotted names nested');
s = mojolearn.Model.read_result({'data', 'indices', 'indptr', 'shape'}, {[5 6], int64([1 0]), int64([0 1 2]), ...
                                int64([2 3])}, struct('ml_form', [5 0]));
check(issparse(s) && isequal(size(s), [2 3]) && full(s(1, 2)) == 5 && full(s(2, 1)) == 6, 'a CSR RESULT is sparse');
% explicit folds (lane adapters-thin K7 rows 7, 8): a nested cell like any other, ONE TREE in the gateway (MATLAB's
% rows from 1 with MOJOLEARN_VALUE_BASE1; the core recognises the folds); core_value leaves the cell as it is
folds = {{[1 2 3], [4 5]}, {[4 5], [1 2 3]}};
check(isequal(mojolearn.Model.core_value(folds), folds), 'core_value leaves explicit folds a cell');
% a cv of explicit folds through the core (cross_validate, when this library serves it)
try
    X = fixture_x();
    n = size(X, 1);
    half = floor(n / 2);
    cv = {{1:half, half + 1:n}, {half + 1:n, 1:half}};
    r = mojolearn.Model.make('Ridge', {});
    [~, ~, scores] = mojolearn.model_selection.cross_validate('estimator', r, 'X', X, 'y', X(:, 1), 'cv', cv);
    check(numel(scores) == 2, 'two explicit folds give two scores');
catch err
    if isempty(strfind(err.message, 'explicit')) && isempty(strfind(err.identifier, 'fail'))
        skip('cross_val_score with explicit folds is not served here: %s', one_line(err.message));
    end
    rethrow(err);
end
% the named-value array parameter (MultiLabelBinarizer classes): a cell of texts TEXTS, an integer array INTEGERS (exact),
% each read back as given
try
    mlb = mojolearn.Model.make('MultiLabelBinarizer', {'classes', {'c', 'a', 'b'}});
    ints = mojolearn.Model.make('MultiLabelBinarizer', {'classes', int64([3 1 2])});
catch err
    skip('MultiLabelBinarizer is not served by this library: %s', one_line(err.message));
end
p = mlb.get_params('classes');
check(iscell(p) && numel(p) == 3 && strcmp(p{1}, 'c'), 'classes as texts read back as given');
p = ints.get_params('classes');
check(isa(p, 'int64') && isequal(p(:)', int64([3 1 2])), 'classes as integers read back exact');
% date-time ticks the core converted (get_param of a DATETIMES value) wrapped as a datetime, NaT kept
ticks = int64([0; intmin('int64')]);
d = mojolearn.Model.datetimes(ticks);
if isa(d, 'datetime')
    check(isnat(d(2)) && year(d(1)) == 1970, 'ticks as datetimes, the core''s NaT a NaT');
else
    check(isequal(d, ticks), 'Octave keeps the ticks');
end
end

% lane adapt2: one light case per second-wave form (tools/ops/adapter_templates/offer.py names each)
function test_second_wave()
t = mojolearn.Model.rich_value({{'w', 1}, {'b', 2}});
check(isequal(t, {['w' char(31) '1'], ['b' char(31) '2']}), 'a cell of tuples is one text per tuple');
% (thin4-g2, D3: digest's TREE is packed by the gateway, ml_tree_node with the leaf kinds: LIST, None, bool, int, str,
% BYTES raw, float, DICT, its key, its ARRAY item 0; the core writes the structure text and the bytes' hex)
h = mojolearn.digest({[], true, int64(3), 'ab', uint8([0 1]), 1, struct('k', int32([1 2]))});
if iscell(h), h = h{1}; end
h = char(h);
check(numel(h) == 64 && all(ismember(h, '0123456789abcdef')), 'digest of a nested value: %s', h);
opt = mojolearn.SGD({single([0.5 -1 0.25])}, 'lr', 0.5);
opt.step({single([0.25 0.5 -0.5])});
p = opt.held_params();
check(isequal(p{1}, single([0.375 -1.25 0.5])), 'the held params stepped: %s', mat2str(p{1}));
check(isequal(opt.momentum, 0), 'a construction value read back');
c = mojolearn.ConstantLR();
check(strcmp(c.kind, 'constant'), 'the class''s constant');
end

function X = fixture_x()
c = conformance_cases();
fx = c.fixtures.shared;
X = reshape(fx.x, fx.cols, fx.rows).';
end

function m = kmeans()
try
    m = mojolearn.Model.make('KMeans', {'n_clusters', 2, 'random_state', 0});
catch err
    skip('KMeans is not served by this library: %s', one_line(err.message));
end
end

function test_internal_helpers()
% the generated data and the MEX are in the subpackage +mojolearn/+internal, called by their full names (Octave does
% not search +mojolearn/private from a classdef method); a name resolved by feval of a text is the schema's form
c = mojolearn.internal.ml_generated();
check(isfield(c, 'schema_hash') && ~isempty(c.schema_hash), 'mojolearn.internal.ml_generated() gave no schema_hash');
mojolearn.internal.mojolearn_mex('loaded');
s = feval('mojolearn.internal.ml_schema_data', 'KMeans');  % (lane adapters-thin Layer 2: one data file)
check(strcmp(s.name, 'KMeans'), 'feval of mojolearn.internal.ml_schema_data gave %s', s.name);
check(isempty(mojolearn.internal.ml_schema_data('NoSuchEstimator')), 'an unknown name has a schema');
end

function test_wrong_abi()
% the header's version is the generated one (ABI 12 since lane CORE-VERIFY; a literal 11 here was refused after the bump)
c = mojolearn.internal.ml_generated();
expect_error(@() mojolearn.Model.gateway('check_abi', c.abi_version - 1), ...
             sprintf('C API version %d', c.abi_version - 1));
mojolearn.Model.gateway('check_abi', c.abi_version);  % (this header's: no refusal)
end

function test_wrong_schema()
expect_error(@() mojolearn.Model.gateway('load', '1'), 'generated from estimator schema 1');
end

function test_error_text()
err = expect_error(@() mojolearn.Model.make('KMeans', {'bogus_parameter', 1}), ...
                   'got an unexpected keyword argument ''bogus_parameter''');
check(strcmp(err.identifier, 'mojolearn:TypeError'), 'identifier %s, not mojolearn:TypeError', err.identifier);
check(strncmp(err.message, 'TypeError: ', 11), 'the message does not start with the class word: %s', err.message);
% a refusal's field lines (core/refusal_fields.mojo) are raised as a mojolearn.Error's Fields (the gateway's builder)
e = mojolearn.Error('mojolearn:UnsupportedModel', 'UnsupportedModel: no reader', struct('source', '/m/a.onnx'));
check(isa(e, 'MException') && strcmp(e.Fields.source, '/m/a.onnx'), 'mojolearn.Error does not carry its fields');
end

function test_free_once()
m = kmeans();
h = m.Handle;
f = m.Family;
check(h ~= 0, 'a new model has no state');
mojolearn.Model.gateway('class', h);  % live: answers its class
delete(m);
check(~isvalid(m), 'the model is valid after delete');
mojolearn.Model.gateway('free', h, f);  % a second free of the same handle: nothing, never an error
expect_error(@() mojolearn.Model.gateway('class', h), '');  % the core refuses the freed handle in words
end

function test_single_double()
X = fixture_x();
a = kmeans();
a.fit(X);
b = kmeans();
b.fit(single(X));
check(isequal(a.predict(X), b.predict(single(X))), 'single and double X predict differently');
centers = a.attribute('cluster_centers_');
check(isa(centers, 'single'), 'cluster_centers_ is %s, not the core''s float32 (single)', class(centers));
check(isequal(size(centers), [2, size(X, 2)]), 'cluster_centers_ is %s', mat2str(size(centers)));
end

function test_layouts()
X = fixture_x();
m = kmeans();
m.fit(X);
p = m.predict(X);
Xt = X.';
check(isequal(m.predict(Xt.'), p), 'a transposed copy predicts differently');
check(isequal(m.predict(X(end:-1:1, :)), p(end:-1:1)), 'reordered rows predict differently');
check(isequal(m.predict(X(:, [1, 2, 3])), p), 'an indexed copy predicts differently');
Xi = int32(round(X * 4));
check(isequal(m.predict(Xi), m.predict(double(Xi))), 'an int32 X predicts differently from its double');
check(isequal(m.predict(logical(X > 5)), m.predict(double(X > 5))), 'a logical X predicts differently');
end

function test_empty_input()
m = kmeans();
err = expect_error(@() m.fit(zeros(0, 3)), '');
check(strncmp(err.identifier, 'mojolearn:', 10), 'identifier %s', err.identifier);
end

function test_text_labels()
X = fixture_x();
y = [repmat({'low'}, 6, 1); repmat({'high'}, 6, 1)];
try
    m = mojolearn.Model.make('RandomForestClassifier', {'n_estimators', 5, 'random_state', 1});
catch err
    skip('RandomForestClassifier is not served by this library: %s', one_line(err.message));
end
m.fit(X, y);
classes = m.attribute('classes_');
check(iscell(classes) && isequal(classes(:), {'high'; 'low'}), 'classes_ is not the sorted text labels');
p = m.predict(X);
check(iscell(p) && numel(p) == numel(y) && all(ismember(p, {'high', 'low'})), 'predict is not the text labels');
s = m.score(X, y);
check(isscalar(s) && s >= 0 && s <= 1, 'score is %g', s);
end

function test_files_params()
X = fixture_x();
m = kmeans();
m.fit(X);
bytes = m.save_model();
check(isa(bytes, 'uint8') && ~isempty(bytes), 'save_model gives no bytes');
check(~isempty(mojolearn.Model.model_format(bytes)), 'model_format is empty');
back = mojolearn.Model.load_model(bytes, 'KMeans');
check(isequal(back.predict(X), m.predict(X)), 'the loaded model predicts differently');
check(isequal(back.fitted_digest(), m.fitted_digest()) || strcmp(mojolearn.Model.column().numeric_mode, 'fast'), ...
      'the loaded model has another digest');
c = m.clone();
check(isequal(c.get_params('n_clusters'), 2), 'clone lost n_clusters');
expect_error(@() c.predict(X), '');  % a clone is unfitted
c.set_params('n_clusters', 3);
check(isequal(c.get_params('n_clusters'), 3), 'set_params did not set n_clusters');
p = m.get_params();
check(isstruct(p) && isfield(p, 'n_clusters'), 'get_params() has no n_clusters');
end

function test_mat_file()
if exist('OCTAVE_VERSION', 'builtin') > 0
    skip('Octave does not save classdef objects to MAT files');
end
m = kmeans();
m.fit(fixture_x());
file = [tempname() '.mat'];
cleanup = onCleanup(@() delete(file));
save(file, 'm');
loaded = load(file);
check(loaded.m.Handle == 0, 'a loaded model has a state handle');
expect_error(@() loaded.m.predict(fixture_x()), 'has no native state');
end

% ---- the estimators' conformance cases (the E records of src/capi/tests/conformance.cases: `conformance_cases`)

function T = replay_estimators(T, shard, nshard, column)
C = conformance_cases();
if shard == 1
    T = run_one(T, 'conformance: the case file is read whole, its counts as its header states', @() case_counts());
    T = run_one(T, 'conformance: the cases are of the library''s schema', ...
                @() mojolearn.Model.gateway('load', C.schema_hash));
    T = run_one(T, 'conformance: every generated class has its cases', @() estimator_coverage(C));
end
for i = 1:size(C.skipped, 1)
    if mod(i - 1, nshard) == shard - 1
        T.skipped = T.skipped + 1;
        fprintf('SKIP %s: %s\n', C.skipped{i, 1}, one_line(C.skipped{i, 2}));
    end
end
for i = 1:numel(C.cases)
    if mod(i - 1, nshard) ~= shard - 1
        continue;
    end
    c = C.cases{i};
    fx = C.fixtures.(c.fixture);
    name = c.estimator;
    T = run_one(T, [name ': constructs with its defaults'], @() swallow(@() make_case(c, {})));
    if c.gpu_only && strcmp(column.device, 'cpu')
        T = run_one(T, [name ': GPU kernels only, its fit refused here'], @() gpu_only_case(c, fx));
        continue;
    end
    if ~isempty(c.param)
        T = run_one(T, [name ': refuses ' c.param ' at its stage'], @() refusal_case(c, fx));
    end
    T = run_one(T, [name ': an unknown fit keyword'], @() unknown_keyword_case(c, fx));
    if c.labels
        T = run_one(T, [name ': numeric labels in the core'], @() labels_case(c, fx));
    end
    if c.targets > 0
        T = run_one(T, [name ': a target axis'], @() targets_case(c, fx));
    end
    if c.digest
        T = run_one(T, [name ': the fitted digest'], @() digest_case(c, fx, column));
    end
    if isstruct(c.device)
        T = run_one(T, [name ': device by its rule'], @() device_case(c, fx, column));
    end
    if isstruct(c.mode)
        T = run_one(T, [name ': numeric_mode by its rule'], @() mode_case(c, fx, column));
    end
    special = ~strcmp(c.fit_form, 'xy');
    if special
        T = run_one(T, [name ': its fit form (' c.fit_form ')'], @() fit_form_case(c, fx));
    end
end
end

function estimator_coverage(C)
% THE REPLAY CANNOT PASS BY DOING NOTHING (audit-matlab): it has cases, and every class the generator wrote (C.offered)
% has its cases or a stated reason (C.skipped); a stale generated file without the list fails here too
check(isfield(C, 'offered'), 'conformance_generated.m has no list of the generated classes: regenerate it');
check(~isempty(C.cases), 'the replay has no estimator case');
covered = [cellfun(@(c) c.estimator, C.cases, 'UniformOutput', false), reshape(C.skipped(:, 1), 1, [])];
missing = setdiff(C.offered, covered);
check(isempty(missing), '%d generated classes have no case and no reason: %s', numel(missing), strjoin(missing, ', '));
% (each case makes its model through mojolearn.<Estimator> itself, make_case: a class missing from the path fails there)
end

function m = make_case(c, extra)
% the case's model: its construct values with `extra` (name-value rows) winning, made through its GENERATED class
% mojolearn.<Estimator> (never Model.make's fallback to the base class: a class the generator did not write must FAIL
% its cases, not pass them through mojolearn.Model; audit-matlab)
args = c.construct;
for k = 1:size(extra, 1)
    j = find(strcmp(args(:, 1), extra{k, 1}), 1);
    if isempty(j)
        args(end + 1, :) = extra(k, :); %#ok<AGROW>
    else
        args{j, 2} = extra{k, 2};
    end
end
args = reshape(args.', 1, []);
m = feval(['mojolearn.' c.estimator], args{:});
check(isa(m, ['mojolearn.' c.estimator]), 'mojolearn.%s made a %s', c.estimator, class(m));
end

function [X, y] = case_xy(c, fx)
% the case's fit data as its fit takes it (capi/tests/capi_smoke.c case_fit_of)
I = mojolearn.Model.consts().inputs;
core = mojolearn.Model.core_method(c.estimator, 'fit');
inputs = core(3);
X = reshape(fx.x, fx.cols, fx.rows).';
if bitand(inputs, I.y_codes)
    y = double(fx.y_codes(:));
elseif bitand(inputs, I.y)
    y = fx.y(:);
else
    y = [];
end
if strcmp(c.fit_form, 'y_only') || (bitand(inputs, I.no_x) && ~isempty(y))
    X = [];
end
if strcmp(c.fit_form, 'label_counts')
    X = ones(fx.rows, 1);
end
if ~isempty(X) && bitand(inputs, I.x3)
    X = mojolearn.Model.shaped(X, [fx.rows, fx.cols, 1]);  % rows x steps x 1 feature
end
if strcmp(c.fit_form, 'y_column')
    X = [];
    y = fx.y(:);
elseif strcmp(c.fit_form, 'y_pairs')
    y = [double(fx.y_codes(:)), fx.y(:)];
end
end

function m = case_fit(c, m, X, y, extra)
% EVERY FIT OF A CASE: the case's X-less partial fit first (before_fit), then the fit with the case's fit keywords
% and `extra` (name-value pairs)
if ~isempty(c.before_fit)
    s = mojolearn.Model.schema_of(c.estimator);
    I = mojolearn.Model.consts().inputs;
    done = false;
    for k = 1:numel(s.method_names)
        core = mojolearn.Model.core_method(c.estimator, s.method_names{k});
        if core(1) == mojolearn.Model.OP_PARTIAL_FIT && bitand(core(3), I.no_x)
            m.apply(s.method_names{k});
            done = true;
            break;
        end
    end
    check(done, 'its case runs an X-less partial fit first, and MATLAB offers none');
end
args = [{'X', X, 'y', y}, reshape(c.fit_keywords.', 1, []), extra];
m.apply('fit', args{:});
end

function gpu_only_case(c, fx)
[X, y] = case_xy(c, fx);
expect_error(@() case_fit(c, make_case(c, {}), X, y, {}), 'needs a GPU');
end

function refusal_case(c, fx)
if strcmp(c.stage, 'construct')
    expect_error(@() make_case(c, {c.param, c.value}), c.text);
else
    m = make_case(c, {c.param, c.value});
    [X, y] = case_xy(c, fx);
    expect_error(@() case_fit(c, m, X, y, {}), c.text);
end
end

function unknown_keyword_case(c, fx)
[X, y] = case_xy(c, fx);
expect_error(@() case_fit(c, make_case(c, {}), X, y, {'bogus', true}), c.unknown_keyword);
end

function labels_case(c, fx)
[X, ~] = case_xy(c, fx);
if isempty(X) || isstruct(X)
    skip('its fit takes no matrix X');
end
labels = double(fx.y_codes(:)) * 10;
m = case_fit(c, make_case(c, {}), X, labels, {});
classes = m.attribute('classes_');
check(isequal(double(classes(:)), [0; 10]), 'classes_ is %s, not [0; 10]', mat2str(double(classes(:))'));
p = m.predict(X);
check(isnumeric(p) && all(ismember(double(p(:)), [0, 10])), 'predict does not give the labels');
s = mojolearn.Model.schema_of(c.estimator);
if any(strcmp(s.method_names, 'score'))
    check(abs(m.score(X, labels) - mean(double(p(:)) == labels)) < 1e-12, 'score is not the accuracy');
else
    expect_error(@() m.score(X, labels), sprintf('AttributeError: ''%s'' object has no attribute ''score''', ...
                                                 c.estimator));
end
end

function targets_case(c, fx)
[X, ~] = case_xy(c, fx);
if isempty(X) || isstruct(X)
    skip('its fit takes no matrix X');
end
Y = [fx.y(:), 2 * fx.y(:)];
m = case_fit(c, make_case(c, {}), X, Y, {});
p = m.predict(X);
check(isequal(size(p), [fx.rows, 2]), 'predict is %s, not %d x 2', mat2str(size(p)), fx.rows);
s = mojolearn.Model.schema_of(c.estimator);
if any(strcmp(s.attributes, 'intercept_'))
    check(numel(m.attribute('intercept_')) == 2, 'intercept_ has not one value per target');
else
    expect_error(@() m.attribute('intercept_'), ...
                 sprintf('AttributeError: ''%s'' object has no attribute ''intercept_''', c.estimator));
end
end

function digest_case(c, fx, column)
[X, y] = case_xy(c, fx);
if strcmp(column.numeric_mode, 'fast')
    m = case_fit(c, make_case(c, {}), X, y, {});
    expect_error(@() m.fitted_digest(), 'digest_ exists in identical mode only');
    return;
end
a = case_fit(c, make_case(c, {}), X, y, {});
b = case_fit(c, make_case(c, {}), X, y, {});
da = a.fitted_digest();
check(~isempty(regexp(da, '^[0-9a-f]{64}$', 'once')), 'the digest is %s', da);
check(strcmp(da, b.fitted_digest()), 'two fits give two digests');
ta = a.training_digest();
check(~isempty(regexp(ta, '^[0-9a-f]{64}$', 'once')), 'the training digest is %s', ta);
check(strcmp(ta, b.training_digest()), 'two fits give two training digests');
end

function device_case(c, fx, column)
d = c.device;
swallow(@() make_case(c, {d.param, column.device}));
if strcmp(column.device, 'cpu')
    other = 'gpu';
    text = d.on_cpu;
else
    other = 'cpu';
    text = d.on_gpu;
end
if ~strcmp(column.device, 'cpu') && d.on_gpu_served
    % device='cpu' on a GPU library is SERVED (core/column_forward.mojo: the CPU column's library beside it answers):
    % the model is made, and fitted where the device is read at the fit
    m = make_case(c, {d.param, other});
    if ~strcmp(d.stage, 'construct')
        [X, y] = case_xy(c, fx);
        m = case_fit(c, m, X, y, {});
        check(m.IsFitted, 'device=''cpu'' on a GPU library: the fit did not run');
    end
elseif strcmp(d.stage, 'construct')
    expect_error(@() make_case(c, {d.param, other}), text);
else
    [X, y] = case_xy(c, fx);
    expect_error(@() case_fit(c, make_case(c, {d.param, other}), X, y, {}), text);
end
end

function mode_case(c, fx, column)
md = c.mode;
[X, y] = case_xy(c, fx);
if strcmp(column.numeric_mode, 'fast')
    expect_error(@() case_fit(c, make_case(c, {md.param, 'identical'}), X, y, {}), md.on_fast);
else
    % an identical library answers `fast` with its identical kernels, on every platform: the fit runs
    m = case_fit(c, make_case(c, {md.param, 'fast'}), X, y, {});
    check(m.IsFitted, 'the fit did not run');
end
end

function fit_form_case(c, fx)
[X, y] = case_xy(c, fx);
m = case_fit(c, make_case(c, {}), X, y, {});
check(m.IsFitted, 'the fit did not run');
end

% ---- the functions' conformance cases (the X records of src/capi/tests/conformance.cases: `function_cases`)

function T = replay_functions(T, shard, nshard)
F = function_cases();
if shard == 1
    T = run_one(T, 'function conformance: the cases are of the library''s schema', ...
                @() mojolearn.Model.gateway('load', F.schema_hash));
    T = run_one(T, 'function conformance: every generated function has its entry', @() function_coverage(F));
end
for i = 1:numel(F.functions)
    if mod(i - 1, nshard) ~= shard - 1
        continue;
    end
    f = F.functions{i};
    if ~isempty(f.skip)
        T.skipped = T.skipped + 1;
        fprintf('SKIP %s: %s\n', f.path, one_line(f.skip));
        continue;
    end
    runnable = {};
    for k = 1:numel(f.cases)
        if isempty(f.cases{k}.skip)
            runnable{end + 1} = f.cases{k}; %#ok<AGROW>
        else
            T.skipped = T.skipped + 1;
            fprintf('SKIP %s (%s): %s\n', f.path, f.cases{k}.source, one_line(f.cases{k}.skip));
        end
    end
    good = runnable(cellfun(@(k) isempty(k.refusal), runnable));
    if f.required_arrays > 0 && isempty(good)
        T.skipped = T.skipped + 1;
        fprintf('SKIP %s: takes %d arrays and has no succeeding case to take them from\n', f.path, f.required_arrays);
    else
        if isempty(good)
            base = struct('arrays', {cell(0, 2)}, 'values', {cell(0, 2)});
        else
            base = good{1};
        end
        T = run_one(T, [f.path ': an unknown keyword'], ...
                    @() expect_error(@() fcall(f, base.arrays, base.values, {'bogus', true}), f.unknown_keyword));
        if isstruct(f.refusal)
            T = run_one(T, [f.path ': its stated refusal'], @() stated_refusal_case(f, base));
        end
        if ~isempty(good)
            T = run_one(T, [f.path ': its public file'], @() public_file_case(f, base));
        end
    end
    for k = 1:numel(runnable)
        T = run_one(T, sprintf('%s (%s)', f.path, runnable{k}.source), @() function_case(f, runnable{k}));
    end
    if f.owes_case
        T.skipped = T.skipped + 1;
        fprintf('SKIP %s: owes a case (no inline case in the schema)\n', f.path);
    end
end
end

function function_coverage(F)
% THE REPLAY CANNOT PASS BY DOING NOTHING (audit-matlab): it has entries and runnable cases, and every function file the
% generator wrote (F.offered, by path) has its entry
check(isfield(F, 'offered'), 'function_conformance_generated.m has no list of the generated functions: regenerate it');
check(~isempty(F.functions), 'the function replay has no entry');
paths = cellfun(@(f) f.path, F.functions, 'UniformOutput', false);
missing = setdiff(F.offered, paths);
check(isempty(missing), '%d generated functions have no entry: %s', numel(missing), strjoin(missing, ', '));
runnable = 0;
for i = 1:numel(F.functions)
    f = F.functions{i};
    if isempty(f.skip)
        runnable = runnable + sum(cellfun(@(k) isempty(k.skip), f.cases));
    end
end
check(runnable > 0, 'the function replay has no runnable case');
end

function [names, outs] = fcall(f, arrays, values, extra)
args = [reshape(arrays.', 1, []), reshape(values.', 1, []), extra];
[names, outs] = mojolearn.Model.call_function_all(f.path, f.spec, args{:});
end

function stated_refusal_case(f, base)
values = base.values;
j = find(strcmp(values(:, 1), f.refusal.param), 1);
if isempty(j)
    values(end + 1, :) = {f.refusal.param, f.refusal.value};
else
    values{j, 2} = f.refusal.value;
end
expect_error(@() fcall(f, base.arrays, values, {}), f.refusal.text);
end

function public_file_case(f, base)
% the generated function file itself (mojolearn.<module>.<name>), its arguments by name
args = [reshape(base.arrays.', 1, []), reshape(base.values.', 1, [])];
feval(f.matlab_name, args{:});
end

function function_case(f, k)
if ~isempty(k.refusal)
    expect_error(@() fcall(f, k.arrays, k.values, {}), k.refusal);
    return;
end
[names, outs] = fcall(f, k.arrays, k.values, {});
for e = 1:numel(k.expect)
    x = k.expect{e};
    j = find(strcmp(names, x.name), 1);
    check(~isempty(j), 'no output named %s (outputs: %s)', x.name, strjoin(names, ', '));
    o = outs{j};
    if x.has_text
        check(iscell(o) || ischar(o), '%s is no text', x.name);
        if iscell(o)
            if isempty(o)
                first = '';
            else
                first = o{1};
            end
        else
            first = o;
        end
        check(strcmp(first, x.text), '%s is "%s", not "%s"', x.name, first, x.text);
        continue;
    end
    if ~isempty(x.shape)
        check(same_shape(o, x.shape), '%s is %s, not of shape %s', x.name, mat2str(size(o)), mat2str(x.shape));
    end
    got = row_major(o);
    check(numel(got) == numel(x.values), '%s has %d values, not %d', x.name, numel(got), numel(x.values));
    check(close_to(got, x.values, x.tolerance), '%s differs from its expectation (tolerance %g)', x.name, x.tolerance);
end
if f.twice && ~any(cellfun(@(o) isa(o, 'mojolearn.Model') || iscell(o) && any(cellfun(@(e) isa(e, ...
        'mojolearn.Model'), o(:))), outs))
    [~, again] = fcall(f, k.arrays, k.values, {});
    check(isequaln(again, outs), 'the same call twice gives other outputs');
end
end

function tf = same_shape(o, shape)
shape = double(shape(:)');
if numel(shape) == 0
    tf = numel(o) == 1;
elseif numel(shape) == 1
    tf = (isvector(o) || isempty(o)) && numel(o) == shape;
else
    a = size(o);
    while numel(a) > 2 && a(end) == 1
        a = a(1:end - 1);
    end
    while numel(shape) > 2 && shape(end) == 1
        shape = shape(1:end - 1);
    end
    tf = isequal(a, shape);
end
end

function v = row_major(o)
% an output's values in the expectations' order: row-major, complex as its (re, im) parts interleaved
if iscell(o)
    v = zeros(1, 0);
    return;
end
if ndims(o) > 2 || size(o, 1) > 1 && size(o, 2) > 1
    o = permute(o, ndims(o):-1:1);
end
o = o(:).';
if ~isreal(o)
    v = reshape([double(real(o)); double(imag(o))], 1, []);
else
    v = double(o);
end
end

function tf = close_to(got, want, tolerance)
if tolerance == 0
    tf = isequaln(got, want);
    return;
end
ok = false(size(want));
for i = 1:numel(want)
    if isnan(want(i))
        ok(i) = isnan(got(i));
    elseif isinf(want(i))
        ok(i) = got(i) == want(i);
    else
        ok(i) = abs(got(i) - want(i)) <= tolerance;
    end
end
tf = all(ok);
end

% ---- THE MEMBER CASES (record kind M; lane mrun-g2, 2026-12-09; the form: docs/plans/CONFORMANCE_MEMBER_CASES.md; the
% records: tools/ops/conformance_cases.py `member_records`; the reference: src/capi/tests/member_cases_run.h, whose
% function each function below names in brackets)
%
% Each M record is ONE CASE: make the case's estimator by name (mojolearn.Model.make: its generated class, else the
% base class by name, as every estimator the library serves), then each call in order through the PUBLIC API:
% m.apply(method, 'X', X, 'y', y, 'sample_weight', w, name, value, ...) (any method by its Python name, its outputs in
% Python's tuple order: the schema's names), m.attribute, m.save_model / Model.model_format / Model.load_model,
% m.clone, m.set_params, m.fitted_digest. A call's inputs are literal (the record's values and arrays, row-major) or
% named earlier results ("$k": a state; "$k.field": an output, passed as the adapter answered it). After the call, the
% refusal that applies on this library's column, or else every expectation that applies, with the C runner's
% meanings. There is NO per-case code. A failing case names its lane, its name, the call index and its op.
%
% MATLAB holds every dtype the expectations name (single, double, int32, int64, uint8, uint32, int8, logical, complex
% single / double, char / cellstr), so `dtype` is compared exactly. MATLAB has no rank 1 or rank 0: an expected shape
% [n] matches an n x 1 or 1 x n array, [] a 1 x 1, and a rank above 2 MATLAB's size with its trailing ones dropped.
% SKIPPED (the case's name and the reason, never passed): an array of dtype BF16 (MATLAB has no 16-bit float), a
% value MATLAB cannot pass as its kind (stated's reasons), a fit's `classes` word other than "none" / "labels" (the
% adapter sends the class word itself).
% Positions: a MATLAB state counts from 1. A value whose parameter type is marked positions is given from 1 (+1 on each
% value >= 0; -1, the core's none, as it is); an expectation the record marks "positions": true is compared from 1 (the
% generator owes that mark: lane mrun-g2 RESULT).
% OWNERSHIP: every model a case makes (its make, a load, a clone, a make call) is deleted at the case's end (its core
% state freed once, mc_case_free); the case's slots keep every input array alive to then.
% Serial within a case by nature (its calls share its states); the cases are sharded like the others (--shard i/n).

function T = replay_members(T, shard, nshard, column)
[R, ~, ~] = read_cases();
for i = 1:numel(R.M)
    if mod(i - 1, nshard) ~= shard - 1
        continue;
    end
    r = R.M{i};
    if ~isa(r, 'containers.Map')
        T = run_one(T, sprintf('member case %d', i), @() check(false, 'member cases: an M record is not an object'));
        continue;
    end
    T = run_one(T, sprintf('member case %s.%s', g(r, 'lane', '?'), g(r, 'name', '?')), @() member_case(r, column));
end
end

function member_case(r, column)
% one M record [mc_run_case]: raises mojolearn_test:skip (another column, or what MATLAB cannot run) or
% mojolearn_test:fail (every failure of the case, each naming its call)
c = containers.Map('KeyType', 'char', 'ValueType', 'any');
c('lane') = g(r, 'lane', '?');
c('name') = g(r, 'name', '?');
c('call') = -1;
c('op') = 'make';
c('fails') = {};
c('column') = column;
c('slots') = containers.Map('KeyType', 'char', 'ValueType', 'any');
cleanup = onCleanup(@() mc_case_free(c));
here = mc_column(column, g(r, 'column', 'any'));
if isempty(here)
    check(false, 'member case %s.%s: a column word this runner does not know: %s', c('lane'), c('name'), ...
          g(r, 'column', ''));
end
if ~here
    skip('member case %s.%s: of another column (%s)', c('lane'), c('name'), g(r, 'column', ''));
end
try
    if mc_files(c, g(r, 'files', {}))
        est = g(r, 'estimator', []);
        proceed = true;
        if ischar(est)
            [model, err] = mc_try(@() mc_make(c, est, g(r, 'construct', {})));
            if ~isempty(model)
                slots = c('slots');
                slots('$self') = struct('kind', 'state', 'model', model, 'cls', est);
            end
            refusal = mc_refusal_here(c, g(r, 'refusal', {}));
            if ~isempty(refusal)
                mc_check_refusal(c, err, refusal);
                proceed = false;
            elseif ~isempty(err)
                mc_fail(c, '%s refused: %s', est, err.message);
                proceed = false;
            end
        end
        calls = g(r, 'calls', {});
        for k = 1:numel(calls)
            if ~proceed, break; end
            c('call') = k - 1;
            try
                mc_call(c, calls{k});
            catch err
                if strcmp(err.identifier, 'mojolearn_test:mcskip'), rethrow(err); end
                % (a record this runner cannot read: a FAIL naming the call, never read as a refusal)
                mc_fail(c, 'the runner could not make the call: %s', one_line(err.message));
            end
        end
    end
catch err
    if strcmp(err.identifier, 'mojolearn_test:mcskip')
        skip('SKIPPED member case %s.%s: %s', c('lane'), c('name'), err.message);
    end
    rethrow(err);
end
fails = c('fails');
check(isempty(fails), '%s', strjoin(fails, ' | '));
end

function mc_fail(c, fmt, varargin)
% [mc_fail] one failure of the case, naming its call
if c('call') < 0
    head = sprintf('member case %s.%s (the make)', c('lane'), c('name'));
else
    head = sprintf('member case %s.%s call %d (%s)', c('lane'), c('name'), c('call'), c('op'));
end
c('fails') = [c('fails'), {[head ': ' one_line(sprintf(fmt, varargin{:}))]}];
end

function mc_skip(fmt, varargin)
error('mojolearn_test:mcskip', fmt, varargin{:});
end

function mc_broken(fmt, varargin)
error('mojolearn_test:mcbroken', fmt, varargin{:});
end

function tf = mc_column(column, word)
% [mc_column_matches]: true / false; [] for a word this runner does not know (the case fails, never skipped)
gpu = strcmp(column.device, 'gpu');
fast = strcmp(column.numeric_mode, 'fast');
switch word
    case 'any'
        tf = true;
    case 'cpu'
        tf = ~gpu;
    case 'gpu'
        tf = gpu;
    case 'identical'
        tf = ~fast;
    case 'fast'
        tf = fast;
    case 'gpu_identical'
        tf = gpu && ~fast;
    case 'gpu_fast'
        tf = gpu && fast;
    case 'gpu_fast_cuda_hip'
        tf = gpu && fast && any(strcmp(column.vendor, {'cuda', 'hip'}));
    otherwise
        tf = [];
end
end

function d = mc_case_dir()
% [mc_case_dir]: $MOJOLEARN_CASE_DIR, else build/capi (the runner runs from the repository root)
d = getenv('MOJOLEARN_CASE_DIR');
if isempty(d)
    d = 'build/capi';
end
end

function s = mc_text(s)
% [mc_text] every {case_dir} replaced
if ischar(s)
    s = strrep(s, '{case_dir}', mc_case_dir());
end
end

function v = mc_base1(v)
% a position value given from 1: +1 on each value >= 0 (-1, the core's none, as it is)
if isstruct(v) && isfield(v, 'data')
    v.data = mc_base1(v.data);
elseif isnumeric(v)
    v(v >= 0) = v(v >= 0) + 1;
end
end

function out = mc_copy(m)
% a copy of a record's object (a containers.Map of any values; the records are the session's cached ones)
out = containers.Map('KeyType', 'char', 'ValueType', 'any');
ks = keys(m);
for k = 1:numel(ks)
    out(ks{k}) = m(ks{k});
end
end

function tf = mc_is_positions(name, names, types)
% whether parameter `name` is of a type marked positions (the schema's param types)
k = find(strcmp(names, name), 1);
tf = ~isempty(k) && numel(types) >= k && ischar(types{k}) && ~isempty(strfind(types{k}, 'positions'));
end

% ---- reading an output: the adapter's answer as data [mc_field, mc_element]

function x = mc_flat(v)
% a MATLAB array read row-major (the last axis varying fastest), as the C runner reads a RESULT field
if ndims(v) <= 2
    x = reshape(v.', [], 1);
else
    x = reshape(permute(v, ndims(v):-1:1), [], 1);
end
end

function f = mc_field(v)
% one output as data: its dtype word, MATLAB size, elements as double (a complex element its (re, im) parts), texts
f = struct('dtype', class(v), 'shape', size(v), 'values', zeros(0, 1), 'texts', {{}}, 'has_texts', false, ...
           'raw', {v});
if isnumeric(v) && isempty(v) && isequal(size(v), [0 0]) && isa(v, 'double')
    f.dtype = 'NONE';  % (Python's None is [])
elseif ischar(v)
    f.dtype = 'TEXT';
    f.has_texts = true;
    f.texts = cellstr(v);
elseif iscell(v) && ~isempty(v) && all(cellfun(@ischar, v(:)))
    f.dtype = 'TEXT';
    f.has_texts = true;
    f.texts = mc_flat(v);
elseif isnumeric(v) || islogical(v)
    words = struct('single', 'F32', 'double', 'F64', 'int32', 'I32', 'int64', 'I64', 'uint8', 'U8', 'uint32', ...
                   'U32', 'int8', 'I8', 'logical', 'BOOL', 'int16', 'I16', 'uint16', 'U16', 'uint64', 'U64');
    if isfield(words, class(v))
        f.dtype = words.(class(v));
    end
    x = mc_flat(v);
    if ~isreal(x)
        f.dtype = strrep(strrep(f.dtype, 'F32', 'C64'), 'F64', 'C128');
        x = reshape([double(real(x)).'; double(imag(x)).'], [], 1);
    end
    f.values = double(x);
end
end

function f = mc_read(c, s, name)
% [mc_read] output `name` of slot `s` ('' its one output): a field, or [] with the reason recorded. A method's answer
% is its outputs by the schema's names; an answer of one output is that output ('', its name and 'value' read it)
f = [];
if strcmp(s.kind, 'answer') || strcmp(s.kind, 'fields')
    if isempty(name)
        if numel(s.values) == 1
            f = mc_field(s.values{1});
        else
            mc_fail(c, 'the call answers %d outputs (%s): the expectation names one (of)', numel(s.values), ...
                    strjoin(s.names, ', '));
        end
        return;
    end
    k = find(strcmp(s.names, name), 1);
    if ~isempty(k) && k <= numel(s.values)
        f = mc_field(s.values{k});
        return;
    end
    if numel(s.values) == 1 && strcmp(s.kind, 'answer')
        f = mc_field(s.values{1});
        return;
    end
end
mc_fail(c, 'the call holds no output %s', name);
end

function f = mc_read_ref(c, ref)
% [mc_read_ref] "$k" or "$k.field" of an earlier call
dot = find(ref == '.', 1);
if isempty(dot)
    head = ref;
    field = '';
else
    head = ref(1:dot - 1);
    field = ref(dot + 1:end);
end
slots = c('slots');
f = [];
if ~isKey(slots, head)
    mc_fail(c, '%s: no earlier result %s (refused, or never made)', ref, head);
    return;
end
f = mc_read(c, slots(head), field);
end

% ---- inputs: values, arrays [mc_values, mc_arrays]

function pairs = mc_values(c, list, names, types)
% the record's values as a name-value cell row; a value whose parameter is marked positions is given from 1
pairs = {};
slots = c('slots');
for k = 1:numel(list)
    v = list{k};
    key = g(v, 'key', '');
    kind = g(v, 'kind', '');
    if strcmp(kind, 'estimator')
        ref = g(v, 'ref', '');
        state = [];
        if isKey(slots, ref)
            state = slots(ref);  % (a containers.Map takes one level of indexing: the slot first, then its field)
        end
        if ~isstruct(state) || ~strcmp(state.kind, 'state')
            mc_broken('value %s: %s is no state of this case', key, ref);
        end
        pairs = [pairs, {key, state.model}]; %#ok<AGROW>
        continue;
    end
    if ~any(strcmp(kind, {'int', 'float', 'bool', 'str', 'None', 'numbers', 'integers', 'texts'}))
        mc_broken('a value of kind %s this runner does not know', kind);
    end
    if any(strcmp(kind, {'str', 'texts'}))
        % ({case_dir} replaced in a copy: the record is the session's cached one)
        v = mc_copy(v);
        if strcmp(kind, 'str')
            v('text') = mc_text(g(v, 'text', ''));
        else
            v('texts') = cellfun(@mc_text, g(v, 'texts', {}), 'UniformOutput', false);
        end
    end
    [value, why] = case_value(v);
    if ~isempty(why)
        mc_skip('MATLAB cannot pass %s', why);
    end
    if mc_is_positions(key, names, types)
        value = mc_base1(value);
    end
    pairs = [pairs, {key, value}]; %#ok<AGROW>
end
end

function a = mc_array(c, m)
% one array of the record: literal (its dtype's MATLAB class, row-major data; X, y and sample_weight of rank 2 or less
% as MATLAB's own array, a rank-1 one a column; any other with its shape stated, mojolearn.Model.shaped), or "$k.field"
% (the earlier output as the adapter answered it)
ref = g(m, 'ref', '');
if ischar(ref) && ~isempty(ref)
    f = mc_read_ref(c, ref);
    if isempty(f)
        mc_broken('array %s: %s cannot be read', g(m, 'key', ''), ref);
    end
    a = f.raw;
    return;
end
key = g(m, 'key', '');
dtype = g(m, 'dtype', '');
data = g(m, 'data', {});
if strcmp(dtype, 'TEXT')
    a = reshape(cellfun(@char, data, 'UniformOutput', false), [], 1);
    return;
end
classes = struct('F32', 'single', 'F64', 'double', 'I32', 'int32', 'I64', 'int64', 'U8', 'uint8', 'I8', 'int8', ...
                 'U32', 'uint32', 'C64', 'single', 'C128', 'double', 'BOOL', 'logical');
if strcmp(dtype, 'BF16')
    mc_skip('array %s is BF16: MATLAB has no 16-bit float class to pass', key);
end
if ~isfield(classes, dtype)
    mc_broken('array %s: a dtype this runner does not know (%s)', key, dtype);
end
shape = nums(g(m, 'shape', {}));
x = nums(data);
if any(strcmp(dtype, {'C64', 'C128'}))
    x = complex(cast(x(1:2:end), classes.(dtype)), cast(x(2:2:end), classes.(dtype)));
elseif strcmp(dtype, 'BOOL')
    x = x ~= 0;
else
    x = cast(x, classes.(dtype));
end
direct = any(strcmp(g(m, 'to', ''), {'x', 'y', 'weights'}));
if numel(shape) == 0
    a = x(1);
    if ~direct
        a = mojolearn.Model.shaped(a, []);
    end
elseif numel(shape) == 1
    a = reshape(x, [], 1);
    if ~direct
        a = mojolearn.Model.shaped(a, shape);
    end
elseif numel(shape) == 2
    a = reshape(x, shape(2), shape(1)).';
    if ~direct
        a = mojolearn.Model.shaped(a, shape);
    end
else
    a = mojolearn.Model.shaped(permute(reshape(x, fliplr(shape)), numel(shape):-1:1), shape);
end
end

% ---- the calls

function [names, n] = mc_out_names(cls, method)
% the method's outputs in Python's tuple order (the schema's: a rich method's outputs but self / none, else the
% method's outputs), and how many outputs the call asks (at least one)
s = mojolearn.Model.schema_of(cls);
mi = mojolearn.Model.method_schema(s, method);
names = {};
if isfield(mi, 'rich') && ~isempty(mi.rich)
    names = mi.rich.out_names(~ismember(mi.rich.out_kinds, {'self', 'none'}));
elseif isfield(mi, 'outputs') && ~isempty(mi.outputs)
    names = mi.outputs;
end
n = max(numel(names), 1);
end

function out = mc_method(c, on, method, call)
% [mc_method] a method call through m.apply: X, y and sample_weight by name, the declared arrays and the values by
% name; its outputs by the schema's names
classes = g(call, 'classes', 0);
if ~any(classes == [0 -1])
    mc_skip('a fit''s classes word %d: the adapter sends the class word itself', classes);
end
s = mojolearn.Model.schema_of(on.cls);
mi = mojolearn.Model.method_schema(s, method);
pnames = {};
ptypes = {};
if isfield(mi, 'param_names'), pnames = mi.param_names; end
if isfield(mi, 'param_types'), ptypes = mi.param_types; end
args = mc_values(c, g(call, 'values', {}), pnames, ptypes);
arrays = g(call, 'arrays', {});
for k = 1:numel(arrays)
    a = arrays{k};
    v = mc_array(c, a);
    switch g(a, 'to', '')
        case 'x'
            args = [{'X', v}, args]; %#ok<AGROW>
        case 'y'
            args = [args, {'y', v}]; %#ok<AGROW>
        case 'weights'
            args = [args, {'sample_weight', v}]; %#ok<AGROW>
        otherwise
            args = [args, {g(a, 'key', ''), v}]; %#ok<AGROW>
    end
end
[names, n] = mc_out_names(on.cls, method);
outs = cell(1, n);
[outs{1:n}] = on.model.apply(method, args{:});
out = struct('kind', 'answer', 'names', {names}, 'values', {outs});
end

function m = mc_make(c, cls, construct)
% [mc_make] a model of `cls` by name (its generated class, else the base class: every estimator the library serves);
% construct values as the E records' (a position parameter given from 1)
for k = 1:numel(construct)
    item = construct{k};
    if ischar(g(item, 'value', []))
        % ({case_dir} replaced in a copy: the record is the session's cached one)
        item = mc_copy(item);
        item('value') = mc_text(item('value'));
        construct{k} = item;
    end
end
[pairs, why] = named(construct);
if ~isempty(why)
    mc_skip('MATLAB cannot pass a construct value: %s', why);
end
s = mojolearn.Model.schema_of(cls);
pnames = {};
ptypes = {};
if isfield(s, 'param_names'), pnames = s.param_names; end
if isfield(s, 'param_types'), ptypes = s.param_types; end
for k = 1:size(pairs, 1)
    if mc_is_positions(pairs{k, 1}, pnames, ptypes)
        pairs{k, 2} = mc_base1(pairs{k, 2});
    end
end
args = reshape(pairs.', 1, []);
m = mojolearn.Model.make(cls, args);
end

function [v, err] = mc_try(fn)
% fn()'s answer and its error ([] when none); a skip or a broken record passes through
v = [];
err = [];
try
    v = fn();
catch e
    if any(strcmp(e.identifier, {'mojolearn_test:mcskip', 'mojolearn_test:mcbroken'}))
        rethrow(e);
    end
    err = e;
end
end

function r = mc_refusal_here(c, list)
% [mc_refusal_here] the refusal of this call that applies on this library's column ([]: none)
r = [];
for k = 1:numel(list)
    here = mc_column(c('column'), g(list{k}, 'column', 'any'));
    if isequal(here, true)
        r = list{k};
        return;
    end
end
end

function mc_check_refusal(c, err, r)
% [mc_check_refusal] the error against refusal `r` (match text / prefix / contains / not_contains / any). Only the
% core's refusal (an error of identifier mojolearn:<class word>) counts; any other is the runner's or MATLAB's, a FAIL.
match = g(r, 'match', '');
want = g(r, 'text', '');
if isempty(err)
    mc_fail(c, 'was not refused (expected %s "%s")', match, want);
    return;
end
if ~strncmp(err.identifier, 'mojolearn:', 10)
    mc_fail(c, 'not the core''s refusal: %s (%s; expected %s "%s")', err.message, err.identifier, match, want);
    return;
end
got = err.message;
% (a refusal's "\n@<name>: <value>" field lines are a mojolearn.Error's Fields: the message is compared)
at = strfind(want, sprintf('\n@'));
message = want;
if ~isempty(at)
    message = want(1:at(1) - 1);
end
switch match
    case 'text'
        good = strcmp(got, want) || (~isempty(at) && strcmp(got, message));
    case 'prefix'
        good = strncmp(got, want, numel(want));
    case 'contains'
        good = ~isempty(strfind(got, want));
    case 'not_contains'
        good = ~isempty(got) && isempty(strfind(got, want));
    case 'any'
        good = ~isempty(got);
    otherwise
        good = false;
end
if ~good
    mc_fail(c, 'refused with got: %s | want (%s): %s', got, match, want);
end
end

% ---- the expectations [mc_close, mc_expect]

function tf = mc_close(got, want, tol, rtol, absolute)
if absolute
    got = abs(got);
    want = abs(want);
end
if isnan(want)
    tf = isnan(got);
elseif tol == 0 && rtol == 0
    tf = typecast(double(got), 'uint64') == typecast(double(want), 'uint64');  % the same bits
elseif isinf(want)
    tf = got == want;
else
    tf = abs(got - want) <= tol + rtol * abs(want);
end
end

function tf = mc_same_shape(got, want)
% MATLAB's size against an expected shape: [] a 1 x 1, [n] n x 1 or 1 x n, a higher rank with trailing ones dropped
if numel(want) == 0
    tf = isequal(got, [1 1]);
elseif numel(want) == 1
    tf = isequal(got, [want 1]) || isequal(got, [1 want]);
else
    while numel(want) > 2 && want(end) == 1
        want(end) = [];
    end
    tf = isequal(got, want);
end
end

function mc_expect(c, s, x)
here = mc_column(c('column'), g(x, 'column', 'any'));
if isempty(here)
    mc_fail(c, 'an expectation''s column word this runner does not know: %s', g(x, 'column', ''));
    return;
end
if ~here
    return;
end
of = g(x, 'of', '');
tol = nums({g(x, 'tolerance', 0)});
rtol = nums({g(x, 'rtol', 0)});
absolute = isequal(g(x, 'abs', false), true);
shift = isequal(g(x, 'positions', false), true);
what = of;
if isempty(what), what = 'its output'; end
f = mc_read(c, s, of);
if isempty(f)
    return;
end
if isKey(x, 'dtype') && ~strcmp(f.dtype, x('dtype'))
    mc_fail(c, '%s: dtype %s, expected %s', what, f.dtype, x('dtype'));
end
if isKey(x, 'shape') && ~mc_same_shape(f.shape, nums(x('shape')))
    mc_fail(c, '%s: shape %s differs from the expected shape %s', what, mat2str(f.shape), mat2str(nums(x('shape'))));
end
if isKey(x, 'text') && (~f.has_texts || isempty(f.texts) || ~strcmp(f.texts{1}, x('text')))
    got = '(no text)';
    if f.has_texts && ~isempty(f.texts), got = f.texts{1}; end
    mc_fail(c, '%s: text got: %s | want: %s', what, got, x('text'));
end
words = {'contains', 'not_contains'};
for w = 1:2
    if ~isKey(x, words{w}), continue; end
    t = '';
    if f.has_texts
        t = [strjoin(reshape(f.texts, 1, []), char(10)) char(10)];
    end
    phrases = x(words{w});
    for p = 1:numel(phrases)
        has = f.has_texts && ~isempty(strfind(t, phrases{p}));
        if has == (w == 2)
            held = 'lacks';
            if w == 2, held = 'holds'; end
            mc_fail(c, '%s: the text %s "%s": %s', what, held, phrases{p}, t(1:min(600, numel(t))));
        end
    end
end
if isKey(x, 'values')
    want = nums(x('values'));
    if shift
        want(want >= 0) = want(want >= 0) + 1;
    end
    if numel(f.values) ~= numel(want)
        mc_fail(c, '%s: %d elements, expected %d', what, numel(f.values), numel(want));
    end
    for i = 1:min(numel(f.values), numel(want))
        if ~mc_close(f.values(i), want(i), tol, rtol, absolute)
            mc_fail(c, '%s[%d] = %.17g, expected %.17g (tolerance %g, rtol %g)', what, i - 1, f.values(i), want(i), ...
                    tol, rtol);
        end
    end
end
words = {'same_as', 'differs_from'};
for w = 1:2
    if ~isKey(x, words{w}), continue; end
    differ = w == 2;
    gf = mc_read_ref(c, x(words{w}));
    if isempty(gf), continue; end
    same = numel(gf.values) == numel(f.values) && f.has_texts == gf.has_texts;
    if same && f.has_texts
        same = isequal(f.texts, gf.texts);
    elseif same
        for i = 1:numel(f.values)
            if differ
                ok = mc_close(f.values(i), gf.values(i), 0, 0, absolute);
            else
                ok = mc_close(f.values(i), gf.values(i), tol, rtol, absolute);
            end
            if ~ok
                same = false;
                break;
            end
        end
    end
    if same == differ
        rel = 'differs from';
        if differ, rel = 'is the same as'; end
        mc_fail(c, '%s %s %s', what, rel, x(words{w}));
    end
end
if isKey(x, 'finite')
    i = find(~isfinite(f.values), 1);
    if ~isempty(i)
        mc_fail(c, '%s[%d] = %g is not finite', what, i - 1, f.values(i));
    end
end
if isKey(x, 'range')
    range = nums(x('range'));
    i = find(~(f.values >= range(1) & f.values <= range(2)), 1);
    if ~isempty(i)
        mc_fail(c, '%s[%d] = %.17g is outside [%g, %g]', what, i - 1, f.values(i), range(1), range(2));
    end
end
if isKey(x, 'rows_sum')
    want = nums({x('rows_sum')});
    % (rank 2: each row; MATLAB holds a rank-1 output as n x 1, so an n x 1 or 1 x n answer is summed whole)
    rows = 1;
    if numel(f.shape) == 2 && all(f.shape > 1)
        rows = f.shape(1);
    end
    cols = 0;
    if rows > 0 && ~isempty(f.values), cols = floor(numel(f.values) / rows); end
    for i = 1:rows
        total = sum(f.values((i - 1) * cols + (1:cols)));
        if ~(abs(total - want) <= tol + rtol * abs(want))
            mc_fail(c, '%s row %d sums to %.17g, expected %g (tolerance %g, rtol %g)', what, i - 1, total, want, ...
                    tol, rtol);
        end
    end
end
if isKey(x, 'monotone') && numel(f.values) > 1
    up = strcmp(x('monotone'), 'up');
    d = diff(f.values);
    if up
        i = find(d < 0, 1);
    else
        i = find(d > 0, 1);
    end
    if ~isempty(i)
        mc_fail(c, '%s is not monotone %s at %d', what, x('monotone'), i);
    end
end
if isKey(x, 'in_set')
    pool = nums(x('in_set'));
    if shift
        pool(pool >= 0) = pool(pool >= 0) + 1;
    end
    for i = 1:numel(f.values)
        found = false;
        for j = 1:numel(pool)
            if mc_close(f.values(i), pool(j), tol, rtol, absolute)
                found = true;
                break;
            end
        end
        if ~found
            mc_fail(c, '%s[%d] = %.17g is in none of the expected values', what, i - 1, f.values(i));
            break;
        end
    end
end
end

% ---- one call of the case [mc_call]

function mc_call(c, call)
op = g(call, 'op', '');
name = g(call, 'name', '');
on_name = g(call, 'on', '');
as = g(call, 'as', '');
c('op') = op;
slots = c('slots');
on = [];
if isKey(slots, on_name)
    on = slots(on_name);  % (a containers.Map takes one level of indexing: the slot first, then its fields)
end
blob = on;
if ~any(strcmp(op, {'make', 'load'})) && (~isstruct(on) || ~strcmp(on.kind, 'state'))
    mc_fail(c, 'on %s: no such state (refused, or never made)', on_name);
    return;
end
switch op
    case 'method'
        [answer, err] = mc_try(@() mc_method(c, on, name, call));
    case 'attribute'
        [answer, err] = mc_try(@() struct('kind', 'fields', 'names', {{name}}, 'values', {{on.model.attribute(name)}}));
    case 'digest'
        [answer, err] = mc_try(@() struct('kind', 'fields', 'names', {{'digest'}}, ...
                                          'values', {{on.model.fitted_digest()}}));
    case 'save'
        [answer, err] = mc_try(@() mc_save(on));
    case 'load'
        if ~isstruct(blob) || ~isfield(blob, 'bytes')
            mc_fail(c, 'load %s: no saved bytes (the save refused, or never made)', on_name);
            return;
        end
        [answer, err] = mc_try(@() struct('kind', 'state', 'model', mojolearn.Model.load_model(blob.bytes, blob.cls), ...
                                          'cls', blob.cls));
    case 'make'
        [answer, err] = mc_try(@() struct('kind', 'state', 'model', mc_make(c, name, g(call, 'construct', {})), ...
                                          'cls', name));
    case 'clone'
        [answer, err] = mc_try(@() struct('kind', 'state', 'model', on.model.clone(), 'cls', on.cls));
    case 'set_params'
        [answer, err] = mc_try(@() mc_set_params(c, on, call));
    otherwise
        mc_fail(c, 'an op this runner does not know: %s', op);
        return;
end
% a state made by this call is the case's (deleted at its end, refused calls after it or not)
if isstruct(answer) && strcmp(answer.kind, 'state')
    key = as;
    if isempty(key), key = sprintf('#%d', c('call')); end
    slots(key) = answer;
end
refusal = mc_refusal_here(c, g(call, 'refusal', {}));
if ~isempty(refusal)
    mc_check_refusal(c, err, refusal);
elseif ~isempty(err)
    what = name;
    if isempty(what), what = op; end
    mc_fail(c, '%s refused: %s', what, err.message);
else
    expect = g(call, 'expect', {});
    for k = 1:numel(expect)
        mc_expect(c, answer, expect{k});
    end
end
% any other answer is kept under `as` (an input or a reference of later calls)
if isstruct(answer) && ~strcmp(answer.kind, 'state') && ~isempty(as) && isempty(err) && isempty(refusal)
    slots(as) = answer;
end
end

function s = mc_save(on)
bytes = on.model.save_model();
s = struct('kind', 'fields', 'names', {{'format', 'length'}}, ...
           'values', {{mojolearn.Model.model_format(bytes), double(numel(bytes))}}, 'bytes', bytes, 'cls', on.cls);
end

function s = mc_set_params(c, on, call)
sch = mojolearn.Model.schema_of(on.cls);
pnames = {};
ptypes = {};
if isfield(sch, 'param_names'), pnames = sch.param_names; end
if isfield(sch, 'param_types'), ptypes = sch.param_types; end
args = mc_values(c, g(call, 'values', {}), pnames, ptypes);
on.model.set_params(args{:});
s = [];
end

% ---- one case's files and its end [mc_files, mc_case_free]

function ok = mc_files(c, files)
ok = true;
for k = 1:numel(files)
    path = fullfile(mc_case_dir(), g(files{k}, 'name', ''));
    dir_ = fileparts(path);
    if ~isempty(dir_) && ~exist(dir_, 'dir')
        mkdir(dir_);
    end
    fid = fopen(path, 'w', 'n', 'UTF-8');
    if fid < 0
        mc_fail(c, 'the case''s file %s could not be written', path);
        ok = false;
        return;
    end
    fwrite(fid, g(files{k}, 'text', ''), 'char');
    fclose(fid);
end
end

function mc_case_free(c)
% every model the case made deleted once (its core state freed), as mc_case_free frees them
slots = c('slots');
names = keys(slots);
for k = 1:numel(names)
    s = slots(names{k});
    if isstruct(s) && strcmp(s.kind, 'state') && isa(s.model, 'mojolearn.Model') && isvalid(s.model)
        delete(s.model);
    end
end
if ~isempty(names)
    remove(slots, names);
end
end

% ---- THE ONE CONFORMANCE CASE FILE (lane adapters-thin, Layer 3): the parser and the replay's data
%
% A record is one line: its kind (F, E, S, V, X, M) then its value's pre-order tokens, TAB-separated: n, t, f, i<int>,
% d<float>, s<text>, a<n> (n values follow), o<n> (n entries: k<key> then the value). An object is a containers.Map
% (a key may be no MATLAB field name), an array a cell row. Read once per session.

function [R, counts, hash] = read_cases()
persistent cache;
path = getenv('MOJOLEARN_CASES');
if isempty(path)
    here = fileparts(mfilename('fullpath'));
    path = fullfile(here, '..', '..', '..', 'src', 'capi', 'tests', 'conformance.cases');
end
if isstruct(cache) && strcmp(cache.path, path)
    R = cache.R;
    counts = cache.counts;
    hash = cache.hash;
    return;
end
fid = fopen(path, 'r', 'n', 'UTF-8');
if fid < 0
    error('mojolearn_test:cases', 'no case file at %s (set MOJOLEARN_CASES)', path);
end
closer = onCleanup(@() fclose(fid));
R = struct('F', {{}}, 'E', {{}}, 'S', {{}}, 'V', {{}}, 'X', {{}}, 'M', {{}});
counts = struct();
hash = '';
while true  % driver-loop: over the file's records
    line = fgetl(fid);
    if ~ischar(line)
        break;
    end
    if isempty(line)
        continue;
    end
    if line(1) == '#'
        w = strsplit(strtrim(line), ' ');
        if numel(w) >= 4 && strcmp(w{2}, 'count')
            counts.(w{3}) = str2double(w{4});
        elseif numel(w) >= 3 && strcmp(w{2}, 'schema_hash')
            hash = w{3};
        end
        continue;
    end
    toks = strsplit(line, char(9), 'CollapseDelimiters', false);
    % (a record kind this runner does not know is an error naming it: a future kind is never skipped silently)
    if ~isfield(R, toks{1})
        error('mojolearn_test:cases', 'conformance.cases: a record of kind ''%s'', which this runner does not know', ...
              toks{1});
    end
    [v, ~] = case_token(toks, 2);
    R.(toks{1}){end + 1} = v;
end
cache = struct('path', path, 'R', {R}, 'counts', counts, 'hash', hash);
end

function [v, at] = case_token(toks, at)
t = toks{at};
at = at + 1;
rest = t(2:end);
switch t(1)
    case 'n'
        v = [];
    case 't'
        v = true;
    case 'f'
        v = false;
    case 'i'
        v = str2double(rest);
    case 'd'
        switch rest
            case 'nan'
                v = NaN;
            case 'inf'
                v = Inf;
            case '-inf'
                v = -Inf;
            otherwise
                v = str2double(rest);
        end
    case 's'
        v = case_unescape(rest);
    case 'a'
        n = str2double(rest);
        v = cell(1, n);
        for k = 1:n
            [v{k}, at] = case_token(toks, at);
        end
    case 'o'
        n = str2double(rest);
        v = containers.Map('KeyType', 'char', 'ValueType', 'any');
        for k = 1:n
            key = case_unescape(toks{at}(2:end));
            [x, at] = case_token(toks, at + 1);
            v(key) = x;
        end
    otherwise
        error('mojolearn_test:cases', 'conformance.cases: the token %s is no value', t);
end
end

function s = case_unescape(t)
if ~any(t == '\')
    s = t;
    return;
end
s = '';
i = 1;
while i <= numel(t)  % driver-loop: over one token's characters
    if t(i) == '\' && i < numel(t)
        c = t(i + 1);
        if c == 'x'
            s(end + 1) = char(hex2dec(t(i + 2:i + 3))); %#ok<AGROW>
            i = i + 4;
            continue;
        end
        switch c
            case 't'
                s(end + 1) = char(9); %#ok<AGROW>
            case 'n'
                s(end + 1) = char(10); %#ok<AGROW>
            case 'r'
                s(end + 1) = char(13); %#ok<AGROW>
            otherwise
                s(end + 1) = c; %#ok<AGROW>
        end
        i = i + 2;
    else
        s(end + 1) = t(i); %#ok<AGROW>
        i = i + 1;
    end
end
end

function v = g(m, key, default)
% a record's entry, or `default` when it has none
if isa(m, 'containers.Map') && isKey(m, key)
    v = m(key);
else
    v = default;
end
end

function x = nums(c)
% a cell row of numbers (or text words "inf" / "nan") as a double row
x = zeros(1, numel(c));
for k = 1:numel(c)
    e = c{k};
    if ischar(e)
        x(k) = str2double(strrep(strrep(lower(e), 'inf', 'Inf'), 'nan', 'NaN'));
    else
        x(k) = double(e);
    end
end
end

function case_counts()
[R, counts, ~] = read_cases();
kinds = {'F', 'E', 'S', 'V', 'X', 'M'};
for k = 1:numel(kinds)
    fprintf('cases %s %d\n', kinds{k}, numel(R.(kinds{k})));
    check(isfield(counts, kinds{k}) && counts.(kinds{k}) == numel(R.(kinds{k})), ...
          'the header counts %s records, the file holds %d', kinds{k}, numel(R.(kinds{k})));
end
C = conformance_cases();
F = function_cases();
fprintf('skipped %d\n', C.skipped_count + F.skipped_count);
check(numel(C.cases) + size(C.skipped, 1) == numel(R.E), 'an estimator record is neither a case nor a skip');
end

% THIS RUNNER'S SKIP RULES (each was matlab_template.py's before Layer 3): WHOLE_SKIPS (the skip kinds whose estimator
% has no case: c_pending / unrouted the core refuses by name, spec, nested, own_smoke); a class the generator did not
% write (no mojolearn.<Estimator>); a value MATLAB cannot pass as its kind (stated_m: "MATLAB cannot pass ..."); a case
% array of a dtype MATLAB has no type for (CASE_DTYPES: BF16)

function [v, why] = stated(kind, value)
% matlab_template.stated_m, at run time (plan.stated_value then MATLAB's form): an int an int64, a whole float
% mojolearn.Model.as_float (else the gateway reads it by the parameter's type), a tuple / integers / array of one element
% and a matrix of one row or column with their rank stated (mojolearn.Model.shaped)
v = [];
why = '';
if ischar(value) && any(strcmp(kind, {'int', 'float', 'bool'}))
    w = lower(strtrim(value));
    if strcmp(kind, 'bool')
        value = any(strcmp(w, {'true', '1', 'yes'}));
        if ~value && ~any(strcmp(w, {'false', '0', 'no'}))
            why = 'the stated value is no bool';
            return;
        end
    else
        value = str2double(strrep(strrep(w, 'inf', 'Inf'), 'nan', 'NaN'));
        if isnan(value) && ~strcmp(w, 'nan')
            why = sprintf('the stated value is no %s', kind);
            return;
        end
    end
end
switch kind
    case {'None', 'none'}
        v = [];
    case 'int'
        if ~isnumeric(value) || ~isscalar(value) || value ~= fix(value)
            why = 'the stated value is no int';
            return;
        end
        v = int64(value);
    case 'float'
        if ~isnumeric(value) || ~isscalar(value)
            why = 'the stated value is no float';
            return;
        end
        v = double(value);
        if isfinite(v) && v == fix(v)
            v = mojolearn.Model.as_float(v);
        end
    case 'bool'
        if ~(islogical(value) || (isnumeric(value) && any(value == [0 1])))
            why = 'the stated value is no bool';
            return;
        end
        v = logical(value);
    case 'str'
        if ~ischar(value)
            why = 'the stated value of kind str is no text';
            return;
        end
        v = value;
    case 'texts'
        v = cellfun(@char, value, 'UniformOutput', false);
    case 'numbers'
        v = nums(value);
        if numel(v) == 1
            v = mojolearn.Model.shaped(v, 1);
        end
    case 'integers'
        v = int64(nums(value));
        if numel(v) == 1
            v = mojolearn.Model.shaped(v, 1);
        end
    case 'array'
        if ~isempty(value) && iscell(value{1})
            rows = numel(value);
            width = numel(value{1});
            m = zeros(rows, width);
            for r = 1:rows
                m(r, :) = nums(value{r});
            end
            v = m;
            if rows == 1 || width == 1
                v = mojolearn.Model.shaped(m, [rows, width]);
            end
        else
            v = nums(value);
            if numel(v) == 1
                v = mojolearn.Model.shaped(v, 1);
            end
        end
    otherwise
        why = sprintf('a value of kind %s, which this adapter''s case form does not have', kind);
end
end

function [pairs, why] = named(list)
% a case's construct (or fit keyword) values as an n x 2 cell, or the reason MATLAB cannot pass one
pairs = cell(0, 2);
why = '';
for k = 1:numel(list)
    c = list{k};
    [v, w] = stated(g(c, 'kind', ''), g(c, 'value', []));
    if ~isempty(w)
        why = sprintf('the value %s: %s', g(c, 'param', ''), w);
        return;
    end
    pairs(end + 1, :) = {g(c, 'param', ''), v}; %#ok<AGROW>
end
end

function C = conformance_cases()
% the estimators' cases as the replay reads them (the struct conformance_generated.m held before Layer 3)
persistent cache;
if isstruct(cache)
    C = cache;
    return;
end
[R, ~, hash] = read_cases();
whole = {'c_pending', 'unrouted', 'spec', 'nested', 'own_smoke'};
forms = {'xy', 'y_only', 'label_counts', 'y_column', 'y_pairs'};
C = struct('schema_hash', hash, 'fixtures', struct(), 'cases', {{}}, 'split_cases', {{}});
fx = R.F{1};
names = keys(fx);
for k = 1:numel(names)
    if ~isvarname(names{k})
        continue;
    end
    f = fx(names{k});
    s = struct('rows', g(f, 'rows', 0), 'cols', g(f, 'cols', 0), 'x', nums(g(f, 'x', {})), ...
               'y', nums(g(f, 'y', {})), 'y_codes', nums(g(f, 'y_codes', {})));
    extra = keys(f);
    for j = 1:numel(extra)
        if ~isfield(s, extra{j}) && isvarname(extra{j})
            e = f(extra{j});
            if iscell(e) && all(cellfun(@isnumeric, e))
                e = nums(e);
            end
            s.(extra{j}) = e;
        end
    end
    C.fixtures.(names{k}) = s;
end
% every class the generator wrote (a classdef of the package other than Model): the coverage check's list
pkg = fileparts(which('mojolearn.Model'));
files = dir(fullfile(pkg, '*.m'));
offered = {};
for k = 1:numel(files)
    n = files(k).name(1:end - 2);
    if ~strcmp(n, 'Model') && exist(['mojolearn.' n], 'class') == 8
        offered{end + 1} = n; %#ok<AGROW>
    end
end
C.offered = sort(offered);
skipped = cell(0, 2);
dropped = 0;
for k = 1:numel(R.E)  % driver-loop: over the estimator records (once per session)
    e = R.E{k};
    name = g(e, 'name', '');
    skip_kind = g(e, 'skip', '');
    if ischar(skip_kind) && any(strcmp(skip_kind, whole))
        skipped(end + 1, :) = {name, skip_kind}; %#ok<AGROW>
        continue;
    end
    if ~any(strcmp(C.offered, name))
        skipped(end + 1, :) = {name, 'not offered by the MATLAB classes'}; %#ok<AGROW>
        continue;
    end
    [construct, why] = named(g(e, 'construct', {}));
    fit_kw = cell(0, 2);
    if isempty(why)
        [fit_kw, why] = named(g(e, 'fit_keywords', {}));
    end
    if ~isempty(why)
        skipped(end + 1, :) = {name, ['MATLAB cannot pass a case value: ' why]}; %#ok<AGROW>
        continue;
    end
    c = struct('estimator', name, 'fixture', g(e, 'fixture', 'shared'), 'param', '', 'value', [], 'stage', '', ...
               'text', '');
    r = g(e, 'refusal', []);
    if isa(r, 'containers.Map')
        [value, rwhy] = stated(g(r, 'kind', ''), g(r, 'value', []));
        if isempty(rwhy)
            c.param = g(r, 'param', '');
            c.value = value;
            c.stage = g(r, 'stage', '');
            c.text = g(r, 'text', '');
        else
            dropped = dropped + 1;  % (the case replays without its refusal: the template's LEFT line)
        end
    end
    c.construct = construct;
    c.fit_keywords = fit_kw;
    c.before_fit = g(e, 'before_fit', '');
    if isempty(c.before_fit), c.before_fit = ''; end
    c.unknown_keyword = g(e, 'unknown_keyword', '');
    c.labels = isequal(g(e, 'labels', false), true);
    c.targets = g(e, 'targets', 0);
    c.digest = isequal(g(e, 'digest', false), true);
    form = g(e, 'fit_form', 'xy');
    if isnumeric(form)
        form = forms{form + 1};
    end
    c.fit_form = form;
    c.gpu_only = isequal(g(e, 'gpu_only', false), true);
    dev = g(e, 'device', []);
    c.device = [];
    if isa(dev, 'containers.Map')
        c.device = struct('param', g(dev, 'param', ''), 'stage', g(dev, 'stage', ''), ...
                          'on_cpu', g(g(dev, 'on_cpu', []), 'text', ''), 'on_gpu', g(g(dev, 'on_gpu', []), 'text', ''), ...
                          'on_gpu_served', isequal(g(g(dev, 'on_gpu', []), 'served', false), true));
    end
    md = g(e, 'mode', []);
    c.mode = [];
    if isa(md, 'containers.Map')
        c.mode = struct('param', g(md, 'param', ''), 'stage', g(md, 'stage', ''), ...
                        'on_fast', g(g(md, 'on_fast', []), 'text', ''));
    end
    C.cases{end + 1} = c;
end
C.skipped = skipped;
for k = 1:numel(R.S)
    s = R.S{k};
    nested = g(s, 'nested', []);
    if ~any(strcmp(C.offered, g(s, 'estimator', ''))) || ...
            (isa(nested, 'containers.Map') && ~any(strcmp(C.offered, g(nested, 'estimator', ''))))
        dropped = dropped + 1;
        continue;
    end
    np = '';
    ne = '';
    if isa(nested, 'containers.Map')
        np = g(nested, 'param', '');
        ne = g(nested, 'estimator', '');
    end
    C.split_cases{end + 1} = struct('estimator', g(s, 'estimator', ''), 'method', g(s, 'method', ''), ...
                                    'rows', g(s, 'rows', 0), 'cols', g(s, 'cols', 0), 'outputs', g(s, 'outputs', 0), ...
                                    'counts', nums(g(s, 'counts', {})), 'nested_param', np, 'nested', ne, ...
                                    'whole', ~isequal(g(s, 'whole', true), false), 'x', nums(g(s, 'x', {})), ...
                                    'y', nums(g(s, 'y', {})));
end
C.skipped_count = size(skipped, 1) + dropped;
cache = C;
end

% a function case's array (row-major data, its stated shape) as the MATLAB value the gateway takes, or a reason
function [a, why] = case_array(m)
types = struct('F32', 'single', 'F64', 'double', 'I32', 'int32', 'I64', 'int64', 'U8', 'uint8', 'I8', 'int8', ...
               'U32', 'uint32', 'C64', 'single', 'C128', 'double');
a = [];
why = '';
dtype = g(m, 'dtype', '');
data = g(m, 'data', {});
if strcmp(dtype, 'TEXT')
    a = reshape(cellfun(@char, data, 'UniformOutput', false), [], 1);
    return;
end
if ~isfield(types, dtype)
    why = sprintf('the array %s of dtype %s has no MATLAB type', g(m, 'key', ''), dtype);
    return;
end
shape = g(m, 'shape', []);
if isempty(shape) && ~iscell(shape)
    rows = g(m, 'rows', numel(data));
    cols = g(m, 'cols', 0);
    if cols
        shape = [rows, cols];
    else
        shape = rows;
    end
else
    shape = nums(shape);
end
x = nums(data);
cls = types.(dtype);
if any(strcmp(dtype, {'C64', 'C128'}))
    x = complex(cast(x(1:2:end), cls), cast(x(2:2:end), cls));
else
    x = cast(x, cls);
end
if prod(shape) ~= numel(x)
    why = sprintf('the array %s''s shape does not hold its data', g(m, 'key', ''));
    return;
end
if numel(shape) <= 1
    a = mojolearn.Model.shaped(reshape(x, [], 1), shape);
elseif numel(shape) == 2
    a = mojolearn.Model.shaped(reshape(x, shape(2), shape(1)).', shape);
else
    a = mojolearn.Model.shaped(permute(reshape(x, fliplr(shape)), numel(shape):-1:1), shape);
end
end

function [v, why] = case_value(m)
% a function case's named value (matlab_template.case_value_m)
kind = g(m, 'kind', '');
fields = struct('int', 'integer', 'float', 'number', 'bool', 'integer', 'str', 'text', 'numbers', 'tuple', ...
                'texts', 'texts', 'integers', 'integers');
raw = [];
if isfield(fields, kind)
    raw = g(m, fields.(kind), []);
end
if isempty(raw) && ~iscell(raw) && any(strcmp(kind, {'int', 'bool'}))
    raw = g(m, 'number', 0);
end
if isempty(raw) && ~iscell(raw) && strcmp(kind, 'float')
    raw = 0;
end
if isempty(raw) && ~iscell(raw) && strcmp(kind, 'str')
    raw = '';
end
[v, why] = stated(kind, raw);
if ~isempty(why)
    why = sprintf('the value %s: %s', g(m, 'key', ''), why);
end
end

function F = function_cases()
% the functions' cases as the replay reads them (the struct function_conformance_generated.m held before Layer 3); the
% spec, MATLAB name, position outputs and required array count of an offered function from its one data file
persistent cache;
if isstruct(cache)
    F = cache;
    return;
end
[R, ~, hash] = read_cases();
F = struct('schema_hash', hash, 'offered', {mojolearn.internal.ml_function_spec()}, 'functions', {{}});
dropped = 0;
for i = 1:numel(R.X)  % driver-loop: over the function records (once per session)
    x = R.X{i};
    path = g(x, 'function', '');
    entry = mojolearn.internal.ml_function_spec(path);
    f = struct('path', path, 'skip', '');
    reason = g(x, 'skip', '');
    if (ischar(reason) && ~isempty(reason)) || isempty(entry)
        if isempty(reason)
            reason = 'not offered by the MATLAB functions (capi/mojolearn_api.json)';
        end
        f.skip = reason;
        F.functions{end + 1} = f;
        continue;
    end
    f.matlab_name = entry.name;
    f.spec = entry.spec;
    f.unknown_keyword = g(x, 'unknown_keyword', '');
    f.refusal = [];
    r = g(x, 'refusal', []);
    if isa(r, 'containers.Map')
        [value, why] = stated(g(r, 'kind', ''), g(r, 'value', []));
        if isempty(why)
            f.refusal = struct('param', g(r, 'param', ''), 'value', {value}, 'text', g(r, 'text', ''));
        else
            dropped = dropped + 1;
        end
    end
    f.required_arrays = entry.required;
    f.owes_case = isequal(g(x, 'owes_case', false), true);
    f.twice = ~isequal(g(x, 'twice', true), false);
    f.cases = {};
    cases = g(x, 'cases', {});
    for j = 1:numel(cases)
        c = cases{j};
        k = struct('source', g(c, 'source', ''), 'skip', '', 'values', {cell(0, 2)}, 'arrays', {cell(0, 2)}, ...
                   'expect', {{}}, 'refusal', '');
        if isempty(k.source), k.source = ''; end
        vals = g(c, 'values', {});
        for q = 1:numel(vals)
            [v, why] = case_value(vals{q});
            if ~isempty(why)
                k.skip = ['MATLAB cannot pass ' why];
                break;
            end
            k.values(end + 1, :) = {g(vals{q}, 'key', ''), v};
        end
        arrs = g(c, 'arrays', {});
        for q = 1:numel(arrs)
            if ~isempty(k.skip), break; end
            [a, why] = case_array(arrs{q});
            if ~isempty(why)
                k.skip = ['MATLAB cannot pass ' why];
                break;
            end
            k.arrays(end + 1, :) = {g(arrs{q}, 'key', ''), a};
        end
        if ~isempty(k.skip)
            dropped = dropped + 1;
            f.cases{end + 1} = k;
            continue;
        end
        ex = g(c, 'expect', {});
        for q = 1:numel(ex)
            e = ex{q};
            name = g(e, 'name', '');
            values = nums(g(e, 'values', {}));
            % an output the manifest marks positions is expected 1-based (Model.m sends "__index_base__" 1); the
            % core's "no position" is -1 in every base (decided item 4), not shifted
            if any(strcmp(entry.positions, name))
                values(values >= 0) = values(values >= 0) + 1;
            end
            text = g(e, 'text', []);
            shape = g(e, 'shape', []);
            if iscell(shape), shape = nums(shape); end
            k.expect{end + 1} = struct('name', name, 'values', values, 'tolerance', nums({g(e, 'tolerance', 0)}), ...
                                       'has_text', ischar(text), 'text', char(text), 'dtype', char(g(e, 'dtype', '')), ...
                                       'shape', shape);
        end
        ref = g(c, 'refusal', '');
        if ischar(ref), k.refusal = ref; end
        f.cases{end + 1} = k;
    end
    F.functions{end + 1} = f;
end
F.skipped_count = dropped;
cache = F;
end
