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
%   Replays capi/tests/conformance.json and capi/tests/function_conformance.json as generated into
%   conformance_generated.m and function_conformance_generated.m (tools/ops/gen_adapters.py --lang matlab), as the R
%   adapter's testthat files replay them (r/mojolearn/tests/testthat/test-conformance.R, test-function-conformance.R).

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
c = conformance_generated();
if ~isfield(c, 'split_cases') || isempty(c.split_cases)
    skip('no split case in conformance_generated.m');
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
% an OUTPUT's container (lane adapters-thin K3 (c): a method's / function's output container stays the adapter's)
tup = struct('container', 'tuple', 'types', {{'int', 'float'}}, 'rows', false);
v = mojolearn.Model.contain([3; 12.5], tup);
check(iscell(v) && isequal(size(v), [1 2]) && v{1} == 3 && v{2} == 12.5, 'a tuple is a cell row of its items');
rows = tup;
rows.rows = true;
v = mojolearn.Model.contain([1 2; 3 4], rows);
check(iscell(v) && numel(v) == 2 && isequal(v{2}, {3, 4}), 'rows: a column cell of cell rows');
d = struct('container', 'dict', 'types', {{'int'}}, 'rows', false);
m = mojolearn.Model.contain({'a'; 'b'}, d, [2; 7]);
check(isa(m, 'containers.Map') && strcmp(m(7), 'b'), 'a keyed state attribute: a Map from the keys read');
check(isequal(mojolearn.Model.contain([], tup), []), 'None stays []');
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
[tree, items] = mojolearn.Model.digest_tree({[], true, int64(3), 'ab', uint8([0 1]), 1, struct('k', int32([1 2]))});
w = tree.ml_tree{1};
kinds = mod(w(1:2:end), 256);
% LIST, None, bool, int, str, BYTES (24), float, DICT, its key, its ARRAY (23, item 0)
check(isequal(kinds, int64([20 4 2 0 3 24 1 22 3 23])) && numel(items) == 1, 'digest''s TREE: %s', mat2str(kinds));
check(strcmp(tree.ml_tree{3}{6}, '0001'), 'bytes as lower-case hex');
opt = mojolearn.SGD({single([0.5 -1 0.25])}, 'lr', 0.5);
opt.step({single([0.25 0.5 -0.5])});
p = opt.held_params();
check(isequal(p{1}, single([0.375 -1.25 0.5])), 'the held params stepped: %s', mat2str(p{1}));
check(isequal(opt.momentum, 0), 'a construction value read back');
c = mojolearn.ConstantLR();
check(strcmp(c.kind, 'constant'), 'the class''s constant');
end

function X = fixture_x()
c = conformance_generated();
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
s = feval('mojolearn.internal.ml_schema_KMeans');
check(strcmp(s.name, 'KMeans'), 'feval of mojolearn.internal.ml_schema_KMeans gave %s', s.name);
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

% ---- the estimators' conformance cases (conformance_generated.m)

function T = replay_estimators(T, shard, nshard, column)
C = conformance_generated();
if shard == 1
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
if strcmp(d.stage, 'construct')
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

% ---- the functions' conformance cases (function_conformance_generated.m)

function T = replay_functions(T, shard, nshard)
F = function_conformance_generated();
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
