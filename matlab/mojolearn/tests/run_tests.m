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
% GNU Octave warns "function .../+mojolearn/+linalg/qr.m shadows a built-in function" for every package function named
% as a built-in (+fft/fft, +linalg/qr, +linalg/svd, +mcrisk/gamma, +image/resize, ...) when the package's folder is
% added to the path: its load-path scan compares the bare file name with the built-ins and ignores the package. A
% package function is reached only by its full name (mojolearn.linalg.qr), in Octave as in MATLAB (which does not
% warn), so the built-in qr is unchanged: the warning is noise in the test output, not a clash, and the names rule
% (a trailing underscore) applies to top-level names only. Off for this run (restored with the rest below).
saved = warning();
cleanup = onCleanup(@() warning(saved));
if exist('OCTAVE_VERSION', 'builtin') > 0
    warning('off', 'Octave:shadowed-function');
end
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
T = struct('passed', 0, 'failed', 0, 'skipped', 0, 'conf_replayed', 0, 'conf_failed', 0, 'conf_open', []);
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
T = conf_close(replay_estimators(T, shard, nshard, column));
T = conf_close(replay_functions(T, shard, nshard));
T = conf_close(replay_members(T, shard, nshard, column));
% the one comparable unit (wave50-cross.md T1 / C2; lane w51-adapters), once for this process: `conf_at`
fprintf('CONFORMANCE replayed %d failed %d\n', T.conf_replayed, T.conf_failed);
fprintf('MATLAB tests: passed %d failed %d skipped %d\n', T.passed, T.failed, T.skipped);
rc = double(T.failed > 0);
end

% ---- the harness

function T = conf_at(T)
% THE ONE COMPARABLE UNIT (wave50-cross.md T1 / C2): a shared case (an E or F record, an M case) opens here; the open
% one is closed first. A case that ran a test is replayed (one of another column or SKIPPED ran none), failed when it
% added a failure; each case of this process once
T = conf_close(T);
T.conf_open = [T.passed, T.failed];
end

function T = conf_close(T)
if ~isempty(T.conf_open)
    if T.passed + T.failed > sum(T.conf_open)
        T.conf_replayed = T.conf_replayed + 1;
        if T.failed > T.conf_open(2)
            T.conf_failed = T.conf_failed + 1;
        end
    end
    T.conf_open = [];
end
end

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
T = run_one(T, 'runtime: every handle method is one of MATLAB''s own names (matlab_own_names.txt)', ...
            @test_matlab_own_names);
end

% audit matlab-mojo: the generator suffixes a core name that is one of MATLAB's own (matlab_template.py MATLAB_OWN, read
% from tools/ops/adapter_templates/matlab_own_names.txt). Its handle section is checked against the live list here: a
% handle method the file lacks fails, naming itself (add it to the file and regenerate). Skipped outside a checkout.
function test_matlab_own_names()
here = fileparts(mfilename('fullpath'));
file = fullfile(fileparts(fileparts(fileparts(here))), 'tools', 'ops', 'adapter_templates', 'matlab_own_names.txt');
if exist(file, 'file') ~= 2
    skip('no checkout beside the package: %s', file);
end
text = fileread(file);
lines = regexp(text, '\r?\n', 'split');
listed = {};
for k = 1:numel(lines)  % (the file's few lines)
    line = strtrim(regexprep(lines{k}, '#.*$', ''));
    if ~isempty(line)
        listed{end + 1} = line; %#ok<AGROW>
    end
end
try
    own = methods('handle');
catch err
    skip('methods(''handle'') is not answered here: %s', err.message);
end
own = own(~strcmp(own, 'handle'));  % (the constructor, where the list names it)
missing = own(~ismember(own, listed));
check(isempty(missing), 'handle methods missing from %s: %s', file, strjoin(missing(:)', ', '));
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
    parts = m.apply_method(s.method, X);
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
    whole = one.apply_method(s.method, X);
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
        % (through feval of its full name, as the MEX's mexCallMATLAB reaches it: GNU Octave found no static
        % mojolearn.Model.warn so, wave 27)
        feval('mojolearn.internal.ml_warn', {sprintf('notice %d', k)}, k);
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
% (thin6-g2: a method's / function's output container is the core's nested RESULT, read by read_result below; lane
% adopt-r-matlab, core-forms B1: a keyed state attribute's map is made from the core's named states, Model.m
% present_models: the test of `keyed_map` is deleted with it)
% THE KEY SEGMENTS and the empty mapping (core-forms AUDIT ADDENDA): a caller's key decoded, an empty dict a struct
s = mojolearn.Model.read_result({'d.a%2Eb', 'd.%s0', 'd.%r0%2E5', 'd.%T'}, {1, 2, 3, 4}, struct('ml_form', [1 0]));
check(isequal(mojolearn.Model.path_parts('d.%i-1'), {'d', '-1'}), 'a negative int key segment');
check(isstruct(s.d) && numel(fieldnames(s.d)) == 4, 'four decoded keys');
meta = struct('ml_form', [1 1], 'nesting', {{'e'}}, 'nesting_forms', 3, 'nesting_counts', 0);
e = mojolearn.Model.read_result({'x'}, {1}, meta);
check(isstruct(e.e) && isempty(fieldnames(e.e)), 'MOJOLEARN_NESTING_MAPPING: an empty struct');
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
% rows from 1, unmarked: the core recognises the folds and shifts them by the call's base, lane core12); core_value
% leaves the cell as it is
folds = {{[1 2 3], [4 5]}, {[4 5], [1 2 3]}};
check(isequal(mojolearn.Model.core_value(folds), folds), 'core_value leaves explicit folds a cell');
splitter = mojolearn.model_selection.check_cv('cv', 2);
again = mojolearn.model_selection.check_cv('cv', splitter);
check(isequal(again, splitter), 'check_cv returns the given splitter');
clear again;
check(isequal(mojolearn.model_selection.check_cv('cv', splitter), splitter), 'the given splitter stays live');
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
% (wave 17, stale since thin8-g2 8e0597eb30: a cell of tuples is ONE nested value the gateway packs as a TREE, and
% rich_value hands it on as it is; the "\x1f"-joined tuple texts this asked for were deleted there)
t = mojolearn.Model.rich_value({{'w', 1}, {'b', 2}});
check(isequal(t, {{'w', 1}, {'b', 2}}), 'a cell of tuples is passed on whole (one TREE value)');
% (thin4-g2, D3: digest's TREE is packed by the gateway, ml_tree_node with the leaf kinds: LIST, None, bool, int, str,
% BYTES raw, float, DICT, its key, its ARRAY item 0; the core writes the structure text and the bytes' hex)
h = mojolearn.digest({[], true, int64(3), 'ab', uint8([0 1]), 1, struct('k', int32([1 2]))});
if iscell(h), h = h{1}; end
h = char(h);
% (wave 23, box job cpc1-0095: digest's output is the core's JSON text, a JSON string, "<64 hex digits>" with its
% quotes (core/schema/functions/runtime.json digest "text": "json"; Model.text_value returns a JSON document as its text,
% as every language does); this asked for the bare digits)
check(numel(h) == 66 && h(1) == '"' && h(end) == '"' && all(ismember(h(2:end - 1), '0123456789abcdef')), ...
      'digest of a nested value: %s', h);
opt = mojolearn.SGD({single([0.5 -1 0.25])}, 'lr', 0.5);
opt.step({single([0.25 0.5 -0.5])});
p = opt.held_params();
check(isequal(p{1}, single([0.375 -1.25 0.5])), 'the held params stepped: %s', mat2str(p{1}));
check(isequal(opt.momentum, 0), 'a construction value read back');
c = mojolearn.ConstantLR('peak_lr', 0.1);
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
% a refusal's field lines (core/refusal_fields.mojo) are raised as a mojolearn.Error's Fields (the gateway's builder);
% (lane matlab-mojo) MATLAB only: Octave has no MException class to extend, so its gateway keeps the field lines in the
% message and never makes a mojolearn.Error
if exist('OCTAVE_VERSION', 'builtin') == 0
    e = mojolearn.Error('mojolearn:UnsupportedModel', 'UnsupportedModel: no reader', struct('source', '/m/a.onnx'));
    check(isa(e, 'MException') && strcmp(e.Fields.source, '/m/a.onnx'), 'mojolearn.Error does not carry its fields');
end
end

function tf = model_is_live(m)
if exist('OCTAVE_VERSION', 'builtin')
    tf = m.is_live();
else
    tf = isvalid(m) && m.is_live();
end
end

function test_free_once()
m = kmeans();
h = m.Handle;
f = m.Family;
check(h ~= 0, 'a new model has no state');
mojolearn.Model.gateway('class', h);  % live: answers its class
delete(m);
check(~model_is_live(m), 'the model is valid after delete');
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
    T = conf_at(T);  % (the one comparable unit: this estimator record)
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
% (wave 2) a generated classdef Octave's parser refuses (C.unloadable) fails here with its own words; first, so a
% later check's failure never hides it (wave 5: the empty-replay check below threw before it was reached)
if isfield(C, 'unloadable') && ~isempty(C.unloadable)
    lines = strcat(C.unloadable(:, 1), {': '}, C.unloadable(:, 2));
    check(false, '%d generated classes do not load as classes: %s', size(C.unloadable, 1), strjoin(lines.', ' | '));
end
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
% (wave 10, as the R and C runners: an OPTIONAL X, "X:F32[n,d]?", sets NO_X beside X (IPWEstimator, the AFT fitters,
% the recurrent classifiers) and keeps the fixture's X; only a fit with no X input at all drops it)
no_x_at_all = bitand(inputs, I.no_x) && ~bitand(inputs, I.X);
% (wave 17, matlab.log VAR / STL / ExponentialSmoothing / AutoARIMA / GEE / MixedLM / MixedGLM x8: a fit of NO data
% input at all, its arrays the constructor's, is given no X either, as the Julia and C runners give none; the fixture's
% X went and the core refused it, "VAR.fit() takes no data")
if strcmp(c.fit_form, 'y_only') || no_x_at_all
    X = [];
end
% (w12-audit: a forecaster's series y ("y:F32[s,o]") goes as the fixture's column, as a user passes it: the gateway
% sends a vector without MOJOLEARN_LAYOUT_Y_MATRIX and the core takes it as ONE series, 1 x n
% (core/member_state_ops.mojo `member_state_y_series`); wave 10's transpose here is reverted)
if strcmp(c.fit_form, 'label_counts')
    % (wave 17, matlab.log MultiLabelBinarizer x3: the C form, X each row's label count (ones) and y the labels back to
    % back, is MATLAB's label sets, one cell per sample, as python_capi/tests/test_conformance.py `python_inputs` cuts
    % it; X and y given beside the sets were refused, "give no X and no y beside it")
    X = [];
    y = num2cell(y(:)).';
end
if ~isempty(X) && bitand(inputs, I.x3)
    if strcmp(c.fit_form, 'epochs')
        % (wave 17, matlab.log SPoC x3 'B is not positive definite': an epochs x channels x times fit that takes each
        % epoch's covariance reads the fixture as n epochs of ONE channel x cols samples, as R's case_xy and
        % capi_smoke.c case_fit_of FIT_EPOCHS do; rows x steps x 1 gave every epoch one sample)
        X = mojolearn.Model.shaped(X, [fx.rows, 1, fx.cols]);
    else
        X = mojolearn.Model.shaped(X, [fx.rows, fx.cols, 1]);  % rows x steps x 1 feature
    end
end
if strcmp(c.fit_form, 'y_column')
    X = [];
    y = fx.y(:);
elseif strcmp(c.fit_form, 'y_pairs')
    y = [double(fx.y_codes(:)), fx.y(:)];
end
end

function m = case_fit(c, m, X, y, extra)
% EVERY FIT OF A CASE: the case's X-less partial fit first (before_fit: the entry's before_fit_method, AutoARIMA's
% 'search', called by its name; lane last-g2: was a scan of the methods for the PARTIAL_FIT op and the no-X bit), then
% the fit with the case's fit keywords and `extra` (name-value pairs)
if ~isempty(c.before_fit)
    s = mojolearn.Model.schema_of(c.estimator);
    check(any(strcmp(s.method_names, c.before_fit)), ...
          sprintf('its case runs %s first, and MATLAB does not offer it', c.before_fit));
    m.apply_method(c.before_fit);
end
% (wave 17: an X or y the case does not give is not passed: a fit of no data, VAR's, takes none at all)
args = {};
if ~isempty(X), args = [args, {'X', X}]; end
if ~isempty(y), args = [args, {'y', y}]; end
args = [args, reshape(c.fit_keywords.', 1, []), extra];
m.apply_method('fit', args{:});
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
% (wave 17, matlab.log ExtraTreesClassifier / GaussianProcessClassifier 'invalid conversion from cell to double': their
% classes_ is the core's "list" container (scikit-learn's `classes_ : list`), a cell of the labels, as Julia's
% Vector{Any} and R's list read it; its numbers are the labels)
if iscell(classes)
    classes = cellfun(@double, classes);
end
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
s = mojolearn.Model.schema_of(c.estimator);
% (wave 17, matlab.log UMAP: the fit takes a target axis and the class has no predict, as in Python (the Julia and R
% replays' rule: `targets` is set from the fit's y alone); one prediction column per target where it has one)
if any(strcmp(s.method_names, 'predict'))
    p = m.predict(X);
    check(isequal(size(p), [fx.rows, 2]), 'predict is %s, not %d x 2', mat2str(size(p)), fx.rows);
end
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
    T = conf_at(T);  % (the one comparable unit: this function record)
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
            % (wave 5, cpc1-0084: 15 functions, mc_barrier, cheby1, verify_compare ...: with no succeeding case the call
            % holds the refused value alone, and a function that requires other values is refused for them first,
            % "cheby1() missing 3 required positional arguments", the core's order, as Python's; so is a call of
            % another column's kernel. That stated refusal cannot be reached here and is SKIPPED with the core's words,
            % as the R, C++, Rust, Go and Lean runners LEAVE it; any other answer is compared)
            why = '';
            if isempty(good)
                why = unreachable_refusal(f, base);
            end
            if isempty(why)
                T = run_one(T, [f.path ': its stated refusal'], @() stated_refusal_case(f, base));
            else
                T.skipped = T.skipped + 1;
                fprintf('SKIP %s: its stated refusal needs values no succeeding case gives (%s)\n', f.path, why);
            end
        end
    end
    for k = 1:numel(runnable)
        T = run_one(T, sprintf('%s (%s)', f.path, runnable{k}.source), @() function_case(f, runnable{k}));
    end
    % (wave 23, box job cpc1-0095: the public file's call ran before the cases and made their first call's state:
    % set_numeric_profile('fp32_v1') there, then its case's "returns the previous default, 'fixed15_v1'" read
    % "fp32_v1"; the file is called after the cases, which see the process as the C runner's cases do)
    if ~isempty(good)
        T = run_one(T, [f.path ': its public file'], @() public_file_case(f, base));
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

function values = refused_values(f, base)
% the base call's values with the stated refusal's value in its parameter's place
values = base.values;
j = find(strcmp(values(:, 1), f.refusal.param), 1);
if isempty(j)
    values(end + 1, :) = {f.refusal.param, f.refusal.value};
else
    values{j, 2} = f.refusal.value;
end
end

function why = unreachable_refusal(f, base)
% the core's words when the stated refusal cannot be reached without a succeeding case (module note above); '' else
why = '';
try
    fcall(f, base.arrays, refused_values(f, base), {});
catch err
    got = err.message;
    if isempty(strfind(got, f.refusal.text)) && ...
       ((~isempty(strfind(got, '() missing ')) && ~isempty(strfind(got, ' required '))) || ...
        ~isempty(strfind(got, 'has no kernel on this library''s column')))
        why = got;
    end
end
end

function stated_refusal_case(f, base)
expect_error(@() fcall(f, base.arrays, refused_values(f, base), {}), f.refusal.text);
end

function public_file_case(f, base)
% the generated function file itself (mojolearn.<module>.<name>), its arguments by name
args = [reshape(base.arrays.', 1, []), reshape(base.values.', 1, [])];
% (wave 5, cpc1-0084 digest: "digest() takes its parameters as name-value pairs") a generated file that declares
% leading arguments by position, digest(value, varargin), is given them by position, in its declared order, read from
% its own first line; every other argument by name
where = which(f.matlab_name);
if isempty(where)
    % (wave 23, box job cpc1-0095: GNU Octave's `which` finds no package function, so digest(value, varargin) read no
    % leading argument and was given its case's names as name-value pairs, "digest() takes its parameters as name-value
    % pairs"; the file is found where its package name puts it, beside this runner's tests/ directory)
    parts = strsplit(f.matlab_name, '.');
    where = fullfile(fileparts(fileparts(mfilename('fullpath'))), strjoin(strcat('+', parts(1:end - 1)), filesep), ...
                     [parts{end} '.m']);
    if ~exist(where, 'file')
        where = '';
    end
end
lead = {};
if ~isempty(where)
    tok = regexp(fileread(where), 'function\s+[^=\n]*=\s*\w+\(([^)]*)\)', 'tokens', 'once');
    if ~isempty(tok)
        lead = strtrim(strsplit(tok{1}, ','));
        lead = lead(~strcmp(lead, 'varargin') & ~cellfun(@isempty, lead));
    end
end
pos = {};
for q = 1:numel(lead)
    j = find(strcmp(args(1:2:end), lead{q}), 1);
    if isempty(j)
        break;
    end
    pos{end + 1} = args{2 * j}; %#ok<AGROW>
    args(2 * j - 1:2 * j) = [];
end
if numel(pos) < numel(lead)
    % (wave 17, matlab.log digest: the file's leading argument, digest(value, ...), is a MATLAB value the case does not
    % hold: the case states the C form, the structure and its items, which the file builds from that value; the file's
    % call cannot be made from it (the C form itself is replayed by function_case))
    skip('%s: its file takes %s by position, which the case (the C form) does not give', f.matlab_name, ...
         strjoin(lead(numel(pos) + 1:end), ', '));
end
feval(f.matlab_name, pos{:}, args{:});
end

function function_case(f, k)
check(isempty(k.fail), '%s', k.fail);
if ~isempty(k.refusal)
    expect_error(@() fcall(f, k.arrays, k.values, {}), k.refusal);
    return;
end
[names, outs] = fcall(f, k.arrays, k.values, {});
for e = 1:numel(k.expect)
    x = k.expect{e};
    [o, found] = output_named(names, outs, x.name);
    check(found, 'no output named %s (outputs: %s)', x.name, strjoin(names, ', '));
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
    if ~isempty(x.contains)
        % lane mrun2-g2 (cases2: function_smoke.c's econtains): the TEXT output (its values one per line, as the C
        % runner reads the NULs between them) holds the substring
        check(iscell(o) || ischar(o), '%s is no text', x.name);
        if iscell(o)
            t = strjoin(reshape(cellfun(@char, o, 'UniformOutput', false), 1, []), char(10));
        else
            t = o;
        end
        check(~isempty(strfind(t, x.contains)), '%s lacks "%s": %s', x.name, x.contains, t(1:min(600, numel(t))));
        continue;
    end
    if ~isempty(x.shape)
        check(same_shape(o, x.shape), '%s is %s, not of shape %s', x.name, mat2str(size(o)), mat2str(x.shape));
    end
    got = row_major(o, x.dtype, numel(x.values));
    % (wave 5: the answer's class and size named, trim_propensity's band 'has 0 values' said neither)
    % (wave 27: a cell answer's items named too, class, size and value each: trim_propensity's band, a cell of size
    % [2 1] read as 0 values, is [] items (the gateway's None) or struct() items (no "band.<i>" field) -- the next run
    % says which, and so whether the core answered (None, None) or the reader lost the fields)
    items = '';
    if iscell(o)
        items = strjoin(cellfun(@item_text, o(:)', 'UniformOutput', false), '; ');
    end
    check(numel(got) == numel(x.values), '%s has %d values, not %d (a %s of size %s; items: %s)', x.name, ...
          numel(got), numel(x.values), class(o), mat2str(size(o)), items);
    check(close_to(got, x.values, x.tolerance), '%s differs from its expectation (tolerance %g)', x.name, x.tolerance);
end
if f.twice
    % lane go-mixins: a state-handle output (the schema's handle_family: compute_propensity_score's p_model,
    % lm_corpus.prepare's corpus) is a NEW state each call, as Python's two calls answer two objects: it is asked only
    % to be there in both, the same count (the Mojo runner's _state_output); every other output the same values. Was:
    % a function with any state output skipped the check whole.
    [~, again] = fcall(f, k.arrays, k.values, {});
    check(numel(again) == numel(outs), 'the same call twice gives %d outputs, not %d', numel(again), numel(outs));
    for j = 1:numel(outs)  % the outputs (a handful)
        if is_state(outs{j})
            check(is_state(again{j}) && numel(again{j}) == numel(outs{j}), ...
                'the same call twice gives no state for %s', names{j});
        else
            check(isequaln(again{j}, outs{j}), 'the same call twice gives another %s', names{j});
        end
    end
end
end

function t = item_text(e)
% one item of a cell answer for a failure message: its class, size and (numbers) its first few values
t = sprintf('%s %s', class(e), mat2str(size(e)));
if (isnumeric(e) || islogical(e)) && ~isempty(e)
    t = [t ' ' mat2str(double(e(1:min(numel(e), 4))))];
end
end

function tf = is_state(o)
% A state output: a model, or a cell of them (a failed fit's entry [])
tf = isa(o, 'mojolearn.Model') || iscell(o) && any(cellfun(@(e) isa(e, 'mojolearn.Model'), o(:)));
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

function [o, found] = output_named(names, outs, name)
% (wave 2, the reader rules of the C, Go, Rust, C++ and Lean runners) the output an expectation names: by its own name;
% else a DOTTED name ("train.0", "distances.indptr", "coeffs.0") walked from the output its first segment names, an
% index into a list (a cell, from 0), a field of a struct or a key of a map, and a sparse matrix's CSR part (indptr,
% indices, data, shape: the core's four fields, 0-based) read off the sparse matrix MATLAB holds
o = [];
j = find(strcmp(names, name), 1);
found = ~isempty(j);
if found
    o = outs{j};
    return;
end
parts = strsplit(name, '.');
j = find(strcmp(names, parts{1}), 1);
if numel(parts) < 2 || isempty(j)
    return;
end
o = outs{j};
for p = parts(2:end)  % the name's segments (a handful)
    s = p{1};
    i = str2double(s);
    if iscell(o) && ~isnan(i) && i >= 0 && i < numel(o)
        o = o{i + 1};
    elseif isstruct(o) && isscalar(o) && isfield(o, s)
        o = o.(s);
    elseif isstruct(o) && isscalar(o) && isfield(o, mojolearn.Model.field_name(s))
        % (wave 23, box job cpc1-0095: a key that is no MATLAB field name, classification_report's 'class 0', is the
        % struct's field under the name the adapter makes valid, Model.field_name; "no output named report.class 0...")
        o = o.(mojolearn.Model.field_name(s));
    elseif isa(o, 'containers.Map') && isKey(o, s)
        o = o(s);
    elseif issparse(o) && ismatrix(o) && any(strcmp(s, {'indptr', 'indices', 'data', 'shape'}))
        [cj, ci, cv] = find(o.');  % (row-major: the transpose's column-major order, each row's columns ascending)
        switch s
            case 'indptr'
                o = [0; cumsum(accumarray(ci(:), ones(numel(ci), 1), [size(o, 1), 1]))];
            case 'indices'
                o = cj(:) - 1;
            case 'data'
                o = full(cv(:));
            otherwise
                o = size(o);
        end
    else
        o = [];
        return;
    end
end
found = true;
end

function v = row_major(o, dtype, n_want)
% an output's values in the expectations' order: row-major, complex as its (re, im) parts interleaved. (wave 2, box job
% cpc1-0080: a complex output whose imaginary parts are all zero, the fft of a unit impulse, is narrowed to real by GNU
% Octave as the MEX returns it (Octave's complex-matrix narrowing); an output expected as C64 / C128, or, under Octave,
% a real one whose expectation holds exactly two values per element (the cases state complex values as (re, im) pairs
% and name no dtype), is read as complex, its imaginary parts the zeros the core wrote: 9 fft cases had "4 values,
% not 8". MATLAB keeps the complex array as the MEX made it.)
if nargin < 2
    dtype = '';
end
if nargin < 3
    n_want = -1;
end
pairs = any(strcmp(dtype, {'C64', 'C128'})) || ...
        (exist('OCTAVE_VERSION', 'builtin') > 0 && isnumeric(o) && isreal(o) && ~isempty(o) && n_want == 2 * numel(o));
if iscell(o)
    % (wave 2, the C runner's flat field and the C++ runner's rule) a tuple / list output of numbers (trim_propensity's
    % band, a cell of one-element arrays) is its items' values in order; any other cell holds no numbers
    % (wave 17, matlab.log trim_propensity x2 / py188 band: a cell of size [2 1] read as no number: its items are cells
    % themselves, a tuple's numbers each a one-item list as the gateway answers them; a nested cell of numbers is read
    % item by item the same way)
    if ~isempty(o) && all(cellfun(@(e) ((isnumeric(e) || islogical(e)) && ~issparse(e)) || iscell(e), o(:)))
        v = cell2mat(cellfun(@(e) row_major(e, dtype), reshape(o, 1, []), 'UniformOutput', false));
    else
        v = zeros(1, 0);
    end
    return;
end
if ndims(o) > 2 || size(o, 1) > 1 && size(o, 2) > 1
    o = permute(o, ndims(o):-1:1);
end
o = o(:).';
if ~isreal(o) || pairs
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

% ---- THE MEMBER CASES (record kind M; lane mrun-g2, 2026-12-09; case form version 2: lane mrun2-g2; the form:
% docs/plans/CONFORMANCE_MEMBER_CASES.md sections 1-5 and 8; the records: tools/ops/conformance_cases.py
% `member_records`; the reference: src/capi/tests/member_cases_run.h, whose function each function below names in
% brackets)
%
% Each M record is ONE CASE: make the case's estimator by name (mojolearn.Model.make: its generated class, else the
% base class by name, as every estimator the library serves), then each call in order through the PUBLIC API:
% m.apply_method(method, 'X', X, 'y', y, 'sample_weight', w, name, value, ...) (any method by its Python name, its outputs in
% Python's tuple order: the schema's names), m.attribute, m.save_model / Model.model_format / Model.load_model,
% m.clone, m.set_params, m.fitted_digest, m.training_digest; version 2: a public function
% (mojolearn.Model.call_function_all, what every generated function file calls), a handle attribute's states (the
% gateway's attribute_states, what m.attribute reads a state attribute with, each adopted as a model), get_params()
% [key] (the gateway's get_param), a named constructor (mojolearn.Model.construct_named, its class the core's answer).
% A call's inputs are literal (the record's values and arrays, row-major; version 2: estimator lists, dicts, array
% values, values read from earlier outputs, arrays as IEEE words or from a fill rule or reshaped) or named earlier
% results ("$k": a state; "$k.field": an output, passed as the adapter answered it). After the call, the refusal that
% applies on this library's column (version 2: every phrase of a list; or_served lets the call be served), or else
% every expectation that applies, with the C runner's meanings (section 5 and 8.4: selections at / row / col, apply,
% relations to another output's view). There is NO per-case code. A failing case names its lane, its name, the call
% index and its op.
%
% VERSION 2 WORDS: a record lists the version-2 words its case uses ("words"); this runner FAILS a case naming a word
% it does not know (mc_words_known, never passed by ignoring a key) and SKIPS one naming a word MATLAB cannot run
% (mc_words_cannot, with the reason).
%
% MATLAB holds every dtype the expectations name (single, double, int32, int64, uint8, uint32, int8, logical, complex
% single / double, char / cellstr), so `dtype` is compared exactly. MATLAB has no rank 1 or rank 0: an expected shape
% [n] matches an n x 1 or 1 x n array, [] a 1 x 1, and a rank above 2 MATLAB's size with its trailing ones dropped.
% SKIPPED (the case's name and the reason, never passed): an array of dtype BF16 (MATLAB has no 16-bit float), a
% value MATLAB cannot pass as its kind (stated's reasons), a fit's `classes` word other than "none" / "labels" (the
% adapter sends the class word itself), a public function MATLAB does not offer. (Lane thin9-g2: a framework make
% runs through mojolearn.Model.from_framework, and get_param's `kind` is the core's word, the gateway's second
% output: neither is skipped any more.)
% Positions: a MATLAB state counts from 1. A value whose parameter type is marked positions is given from 1 (+1 on each
% value >= 0; -1, the core's none, as it is); an expectation the record marks "positions": true is compared from 1: its
% values, in_set, not_in and partition.
% OWNERSHIP: every model a case makes (its make, a load, a clone, a make call, a handle attribute's states, a state
% taken from an output) is deleted at the case's end (its core state freed once, mc_case_free); the case's slots keep
% every input array alive to then.
% Serial within a case by nature (its calls share its states); the cases are sharded like the others (--shard i/n).

function w = mc_words_known()
% [mc_word_known] the version-2 words this runner implements (tools/ops/conformance_cases.py V2_WORDS)
w = {'ref', 'refs', 'dict', 'array_value', 'vector', 'construct_lists', 'from', 'bits', 'fill', 'reshape', ...
     'function', 'result', 'states', 'training_digest', 'get_param', 'ctor', 'make_only', 'at', 'row', 'col', ...
     'apply', 'nan', 'absent', 'count', 'partition', 'distinct', 'not_in', 'less_than', 'at_most', 'ratio_to', ...
     'shape_any', 'ref_at', 'ref_row', 'ref_col', 'ref_apply', 'ref_scale', 'ref_shift', 'ref_plus', 'ref_minus', ...
     'case_dir_expect', 'or_served', 'contains_all', 'hex', 'framework', ...
     ... % lane adopt-r-matlab: the words of src/capi/tests/member_cases_core_forms.json (core-forms)
     'present', 'get_params', 'closed', 'items_refuse', 'state_save', 'state_load', 'attribute_cm', 'named_fit'};
end

function why = mc_words_cannot(word) %#ok<INUSD>
% the version-2 words MATLAB cannot run, each with its reason ('' for any other word). (Lane thin9-g2: 'framework'
% left it: mojolearn.Model.from_framework makes it. Lane adopt-r-matlab: the core-forms words left it, taught to
% mc_call; none is left.)
why = '';
end

function T = replay_members(T, shard, nshard, column)
[R, ~, ~] = read_cases();
for i = 1:numel(R.M)
    if mod(i - 1, nshard) ~= shard - 1
        continue;
    end
    r = R.M{i};
    T = conf_at(T);  % (the one comparable unit: this member case)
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
c('owned') = {};
cleanup = onCleanup(@() mc_case_free(c));
here = mc_column(column, g(r, 'column', 'any'));
if isempty(here)
    check(false, 'member case %s.%s: a column word this runner does not know: %s', c('lane'), c('name'), ...
          g(r, 'column', ''));
end
if ~here
    skip('member case %s.%s: of another column (%s)', c('lane'), c('name'), g(r, 'column', ''));
end
% version 2 [mc_word_known]: every word the case uses is one this runner implements (a partly updated runner never
% passes a case by ignoring a key); a word MATLAB cannot run SKIPS the case with the reason
words = g(r, 'words', {});
for k = 1:numel(words)
    why = mc_words_cannot(words{k});
    if ~isempty(why)
        skip('SKIPPED member case %s.%s: word %s: %s', c('lane'), c('name'), words{k}, why);
    end
    check(any(strcmp(words{k}, mc_words_known())), 'member case %s.%s: a word this runner does not implement: %s', ...
          c('lane'), c('name'), words{k});
end
try
    if mc_files(c, g(r, 'files', {}))
        est = g(r, 'estimator', []);
        proceed = true;
        if ischar(est)
            [state, err] = mc_try(@() mc_make(c, est, g(r, 'construct', {})));
            if ~isempty(state)
                slots = c('slots');
                slots('$self') = state;
            end
            refusal = mc_refusal_here(c, g(r, 'refusal', {}));
            if isempty(err) && mc_or_served(refusal)
                refusal = [];  % version 2: served, so checked
            end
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
           'raw', {v}, 'stored', []);
% (wave 17, matlab.log py188 band '0 elements': a cell whose items are one-item cells (a tuple's numbers as the gateway
% answers them) is read as the cell of those items, then as the list of numbers below)
if iscell(v) && ~isempty(v) && all(cellfun(@(e) iscell(e) && numel(e) == 1, v(:)))
    v = cellfun(@(e) e{1}, v, 'UniformOutput', false);
end
% (wave 23, box job cpc1-0095: a "container_rows" attribute, GaussianProcessRegressor's optimizer_runs_ of one
% (iterations, evaluations, stop, log marginal likelihood) tuple per run, is a cell of rows, each a cell of numbers or a
% numeric vector of one width; its elements are its rows, r x w, as the C runner reads the field: p3gp failed 0 elements
% against 4. Items keep the class they share, else double)
if iscell(v) && ~isempty(v) && all(cellfun(@mc_is_number_row, v(:))) && ...
        numel(unique(cellfun(@numel, v(:)))) == 1
    rows = cellfun(@mc_number_row, v(:), 'UniformOutput', false);
    if numel(unique(cellfun(@class, rows, 'UniformOutput', false))) > 1
        rows = cellfun(@double, rows, 'UniformOutput', false);
    end
    v = vertcat(rows{:});
end
% (version 2 `from` / `states`: a session tensor is its id, an int64, as the core answers it)
if isa(v, 'mojolearn.Tensor')
    v = reshape(int64(arrayfun(@(t) t.Id, v)), [], 1);
elseif iscell(v) && ~isempty(v) && all(cellfun(@(e) isa(e, 'mojolearn.Tensor'), v(:)))
    v = reshape(int64(cellfun(@(t) t.Id, v)), [], 1);
elseif iscell(v) && ~isempty(v) && all(cellfun(@(e) (isnumeric(e) || islogical(e)) && isscalar(e) && ...
                                                ~issparse(e), v(:)))
    % (wave 5, matlab.log ~14 member failures 'element 0 is outside its 0' / 'dtype cell, expected F64': a "list"
    % container attribute, fit_loop_ / Cs_ / classes_ of the core's list form, is a cell of numbers; its numbers are
    % the elements, in the class they share (double when they differ), as the C runner reads the list)
    cls = unique(cellfun(@class, v(:), 'UniformOutput', false));
    if numel(cls) == 1
        v = reshape(cellfun(@(e) e, v(:)), [], 1);
    else
        v = reshape(cellfun(@double, v(:)), [], 1);
    end
end
f.shape = size(v);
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
    % (wave 33, job 0101 fn40 / fn681 "dtype F32, expected C64": GNU Octave narrows a complex array whose imaginary
    % parts are all zero to real when mc_flat reshapes it, `keep_complex`'s note, so the form is read BEFORE the
    % flattening; the parts of a narrowed one are its reals and zeros)
    cplx = ~isreal(v);
    x = mc_flat(v);
    if cplx
        f.dtype = strrep(strrep(f.dtype, 'F32', 'C64'), 'F64', 'C128');
        x = reshape([real(x).'; imag(x).'], [], 1);
    end
    f.stored = x;  % (version 2 `bits`: the elements row-major in their own class, a complex one's parts)
    f.values = double(x);
end
end

function tf = mc_is_number_row(e)
% one row of a "container_rows" answer: a cell of number scalars (a tuple, as the gateway answers it) or a numeric vector
% of more than one element (a cell of number scalars alone is a list, read below as its numbers)
num = @(i) (isnumeric(i) || islogical(i)) && isscalar(i) && ~issparse(i);
tf = (iscell(e) && ~isempty(e) && all(cellfun(num, e(:)))) || ...
     ((isnumeric(e) || islogical(e)) && isvector(e) && ~isscalar(e) && ~issparse(e));
end

function r = mc_number_row(e)
% that row as a 1 x w numeric row, in the class its items share (double when they differ)
if iscell(e)
    if numel(unique(cellfun(@class, e(:), 'UniformOutput', false))) == 1
        r = reshape([e{:}], 1, []);
    else
        r = reshape(cellfun(@double, e(:)), 1, []);
    end
else
    r = reshape(e, 1, []);
end
end

function w = mc_stored_word(e)
% the stored word of one element (its bytes in the host's order, read most significant first): version 2 `bits`
if islogical(e)
    e = uint8(e);
end
b = typecast(e, 'uint8');
w = lower(reshape(dec2hex(fliplr(b), 2).', 1, []));
end

function u = mc_word_uint(word)
% a hexadecimal word (2, 4, 8 or 16 digits) as the unsigned integer of its size (16 digits: two exact halves)
switch numel(word)
    case 2
        u = uint8(hex2dec(word));
    case 4
        u = uint16(hex2dec(word));
    case 8
        u = uint32(hex2dec(word));
    case 16
        u = bitor(bitshift(uint64(hex2dec(word(1:8))), 32), uint64(hex2dec(word(9:16))));
    otherwise
        mc_broken('a bits word of %d digits', numel(word));
end
end

function f = mc_read(c, s, name, quiet)
% [mc_read, mc_read_quiet] output `name` of slot `s` ('' its one output): a field, or [] with the reason recorded
% (`quiet`: nothing recorded, the `absent` check). A method's answer is its outputs by the schema's names; an answer
% of one output is that output ('', its name and 'value' read it). An output the adapter answers as [] (None, never
% answered) is absent to `absent`. A field the gateway cannot answer in the core's form (s.unknown: get_param's kind
% of a value two kinds share) SKIPS the case with its reason.
if nargin < 4
    quiet = false;
end
f = [];
if ~isstruct(s) || ~isfield(s, 'kind')
    % (wave 27, matlab.log py265 / lack_b2_mlb / p3nn2b_generator: "the call holds no output 0" said nothing of what
    % the slot held; its class, size and fields are named so the next run settles the cause)
    if ~quiet
        held = '';
        if isstruct(s), held = strjoin(fieldnames(s)', ', '); end
        mc_fail(c, 'the call holds no output %s (the slot is a %s of size %s; fields: %s)', name, class(s), ...
                mat2str(size(s)), held);
    end
    return;
end
if isfield(s, 'unknown') && ~isempty(s.unknown) && any(strcmp(s.unknown(:, 1), name))
    j = find(strcmp(s.unknown(:, 1), name), 1);
    mc_skip('%s', s.unknown{j, 2});
end
if strcmp(s.kind, 'answer') || strcmp(s.kind, 'fields')
    if isempty(name)
        if numel(s.values) == 1
            f = mc_field(s.values{1});
        elseif ~quiet
            mc_fail(c, 'the call answers %d outputs (%s): the expectation names one (of)', numel(s.values), ...
                    strjoin(s.names, ', '));
        end
        return;
    end
    k = find(strcmp(s.names, name), 1);
    if ~isempty(k) && k <= numel(s.values)
        v = s.values{k};
        if quiet && isa(v, 'double') && isequal(size(v), [0 0])
            return;  % (None: absent)
        end
        f = mc_field(v);
        return;
    end
    % a dotted name (CONFORMANCE_MEMBER_CASES.md section 5, "Names of nested outputs"): "<output>.<j>" walks the
    % output's nested items; for an answer of one value, "<j>..." walks from its root (a RESULT read of a list)
    parts = strsplit(name, '.');
    k = find(strcmp(s.names, parts{1}), 1);
    if numel(parts) > 1 && ~isempty(k) && k <= numel(s.values)
        [w, ok] = mc_walk(s.values{k}, parts(2:end));
        if ok
            f = mc_field(w);
            return;
        end
    elseif ~isempty(s.values) && (mc_is_index(parts{1}) || (numel(s.values) == 1 && numel(parts) > 1))
        % (wave 32: a name that starts at an item segment walks the answer's root, which Model.result_value answers
        % as the first output for a list root even when the manifest names several flat outputs: py265's "0.0",
        % lack_b2_mlb's "0", p3nn2b_generator's "0")
        if mc_is_index(parts{1})
            rest = parts;
        else
            rest = parts(2:end);
        end
        [w, ok] = mc_walk(s.values{1}, rest);
        if ok
            f = mc_field(w);
            return;
        end
    end
    if numel(s.values) == 1 && strcmp(s.kind, 'answer') && ~quiet
        f = mc_field(s.values{1});
        return;
    end
    if strcmp(name, 'value') && strcmp(s.kind, 'answer')
        % mc_read's "else the call's scalar" (member_cases_run.h:426, the C call's *value): the one scalar output of
        % several (lane w14-core: Sequential.loss_and_grads answers loss and grads; 'value' is its loss)
        scalars = s.values(cellfun(@(x) isnumeric(x) && isscalar(x), s.values));
        if numel(scalars) == 1
            f = mc_field(scalars{1});
            return;
        end
    end
end
if ~quiet
    mc_fail(c, 'the call holds no output %s', name);
end
end

function tf = mc_is_index(p)
tf = ~isempty(p) && all(p >= '0' & p <= '9');
end

function [v, ok] = mc_walk(v, parts)
% a nested answer's item at `parts`: each part keys a struct / containers.Map or indexes a cell array (0-based; never an
% element of a numeric array)
ok = false;
for j = 1:numel(parts)  % small-loop(a dotted name's few parts)
    p = parts{j};
    if iscell(v) && mc_is_index(p) && str2double(p) < numel(v)
        v = v{str2double(p) + 1};
    elseif isstruct(v) && isscalar(v) && isvarname(p) && isfield(v, p)
        v = v.(p);
    elseif isstruct(v) && isscalar(v) && isfield(v, mojolearn.Model.field_name(p))
        % (wave 23, box job cpc1-0095: the one nested reader names a field that is no MATLAB name by Model.field_name,
        % an item segment "0" the field 'x0' (Model.read_result): a split's pairs "<j>.0" / "<j>.1", a ragged output's
        % rows "0", "1" were "the call holds no output 0" in py265, lack_b2_mlb and p3nn2b_generator)
        v = v.(mojolearn.Model.field_name(p));
    elseif isa(v, 'containers.Map') && isKey(v, p)
        v = v(p);
    else
        return;
    end
end
ok = true;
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

function m = mc_state_of(c, ref, what)
% the model of state `ref` of the case, or a broken record
slots = c('slots');
state = [];
if isKey(slots, ref)
    state = slots(ref);  % (a containers.Map takes one level of indexing: the slot first, then its field)
end
if ~isstruct(state) || ~strcmp(state.kind, 'state')
    mc_broken('%s: %s is no state of this case', what, ref);
end
m = state.model;
end

function items = mc_refs(c, refs, names, what)
% version 2 `refs` [mc_ref_handles, mc_joined]: an estimator list as MATLAB holds one (core_value's model list): its
% models and the words 'drop' / 'passthrough', each a {name, item} pair when the list is named
items = cell(1, numel(refs));
for k = 1:numel(refs)
    if any(strcmp(refs{k}, {'drop', 'passthrough'}))
        items{k} = refs{k};
    else
        items{k} = mc_state_of(c, refs{k}, what);
    end
    if ~isempty(names)
        items{k} = {names{k}, items{k}};
    end
end
end

function d = mc_dict(v)
% version 2 `dict` [mc_value_dict]: a dict as the gateway takes one where the type takes a dict: {key, number} rows (one TREE dict)
% (a numeric key as its number); a dict holding a text value as a containers.Map (the gateway's dict node by node)
keys_ = g(v, 'dict_keys', {});
numbers = g(v, 'dict_numbers', {});
texts = g(v, 'dict_texts', {});
numeric = isequal(g(v, 'numeric_keys', false), true);
any_text = any(cellfun(@(t) ~isempty(t), texts));
d = cell(numel(keys_), 2);
for k = 1:numel(keys_)
    key = keys_{k};
    if numeric
        key = str2double(key);
    end
    if any_text && ~isempty(texts{k})
        d(k, :) = {key, texts{k}};
    else
        d(k, :) = {key, nums(numbers(k))};
    end
end
% (wave 17, matlab.log class_weight x5: a dict of numbers given as {key, number} rows reached a parameter whose type
% takes a dict OR a list (class_weight) as a list of pairs, scikit-learn's multi-output form, "For multi-output,
% class_weight should be a list of dicts": every dict is a containers.Map, the gateway's dict node by node, whatever
% its values; an empty dict too)
if isempty(keys_)
    d = containers.Map();
elseif numeric
    d = containers.Map(cell2mat(d(:, 1)).', d(:, 2).', 'UniformValues', false);
else
    d = containers.Map(d(:, 1).', d(:, 2).', 'UniformValues', false);
end
end

function a = mc_array_value(key, tuple, cols)
% version 2 `array_value`: MOJOLEARN_VALUE_ARRAY's row-major elements as a MATLAB matrix (cols > 0) or column (cols
% 0), its rank stated where MATLAB's size would not tell it (mojolearn.Model.shaped)
x = nums(tuple);
if isempty(cols) || cols == 0
    a = mojolearn.Model.shaped(reshape(x, [], 1), numel(x));
    return;
end
rows = numel(x) / cols;
if rows ~= fix(rows)
    mc_broken('array value %s: %d elements in rows of %d', key, numel(x), cols);
end
a = reshape(x, cols, rows).';
if rows == 1 || cols == 1
    a = mojolearn.Model.shaped(a, [rows, cols]);
end
end

function x = mc_from(c, v)
% version 2 `from`: a value read from an earlier output (int / float: its first element; integers: its elements as
% int64; tensors: the session tensors as the adapter answered them, else by their ids)
ref = g(v, 'from', '');
f = mc_read_ref(c, ref);
if isempty(f)
    mc_broken('value %s: %s cannot be read', g(v, 'key', ''), ref);
end
kind = g(v, 'kind', '');
if strcmp(kind, 'tensors')
    if isa(f.raw, 'mojolearn.Tensor') || (iscell(f.raw) && ~isempty(f.raw) && ...
                                          all(cellfun(@(e) isa(e, 'mojolearn.Tensor'), f.raw(:))))
        x = f.raw;
    else
        x = arrayfun(@(id) mojolearn.Tensor([], int64(id)), f.values(:).', 'UniformOutput', false);
    end
    return;
end
% (an int64 output read as its exact elements [mc_word], never through a double)
if isa(f.stored, 'int64')
    ints = reshape(f.stored, 1, []);
else
    ints = int64(fix(f.values(:).'));
end
if strcmp(kind, 'integers')
    x = ints;
    if numel(x) == 1
        x = mojolearn.Model.shaped(x, 1);
    end
    return;
end
if isempty(f.values)
    mc_broken('value %s: %s holds no element', g(v, 'key', ''), ref);
end
if strcmp(kind, 'int')
    x = ints(1);
else
    x = f.values(1);
end
end

function pairs = mc_values(c, list, names, types)
% [mc_values_h] the record's values as a name-value cell row; a value whose parameter is marked positions is given
% from 1. Version 2: refs (an estimator list), a dict, an array value, a value read from an earlier output (from).
pairs = {};
for k = 1:numel(list)
    v = list{k};
    key = g(v, 'key', '');
    kind = g(v, 'kind', '');
    if ischar(g(v, 'from', []))
        value = mc_from(c, v);
        if mc_is_positions(key, names, types)
            value = mc_base1(value);
        end
        pairs = [pairs, {key, value}]; %#ok<AGROW>
        continue;
    end
    if strcmp(kind, 'estimator')
        pairs = [pairs, {key, mc_state_of(c, g(v, 'ref', ''), sprintf('value %s', key))}]; %#ok<AGROW>
        continue;
    end
    if strcmp(kind, 'estimators')
        pairs = [pairs, {key, mc_refs(c, g(v, 'refs', {}), g(v, 'names', {}), sprintf('value %s', key))}]; %#ok<AGROW>
        continue;
    end
    if strcmp(kind, 'dict')
        pairs = [pairs, {key, mc_dict(v)}]; %#ok<AGROW>
        continue;
    end
    if strcmp(kind, 'array')
        value = mc_array_value(key, g(v, 'tuple', {}), g(v, 'cols', 0));
        if mc_is_positions(key, names, types)
            value = mc_base1(value);
        end
        pairs = [pairs, {key, value}]; %#ok<AGROW>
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
direct = any(strcmp(g(m, 'to', ''), {'x', 'y', 'weights'}));
weights = strcmp(g(m, 'to', ''), 'weights');
if ischar(ref) && ~isempty(ref)
    f = mc_read_ref(c, ref);
    if isempty(f)
        mc_broken('array %s: %s cannot be read', g(m, 'key', ''), ref);
    end
    a = f.raw;
    shape = nums(g(m, 'shape', {}));
    if isempty(shape)
        return;
    end
    % version 2 `reshape`: the same elements (row-major, in their class) under another shape
    x = mc_flat(a);
    if prod(shape) ~= numel(x)
        mc_broken('array %s: %s holds %d elements, the reshape asks %d', g(m, 'key', ''), ref, numel(x), prod(shape));
    end
    a = mc_shaped_array(x, shape, direct, weights);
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
cls = classes.(dtype);
if isKey(m, 'bits')
    % version 2 `bits` [mc_bits_bytes]: each word the element's (a complex element's part's) bytes, as stored
    words = m('bits');
    x = zeros(1, numel(words), cls);
    if strcmp(cls, 'logical'), x = false(1, numel(words)); end
    for k = 1:numel(words)
        u = mc_word_uint(words{k});
        if strcmp(cls, 'logical')
            x(k) = u ~= 0;
        else
            x(k) = typecast(u, cls);
        end
    end
elseif isKey(m, 'fill')
    x = mc_fill(m('fill'), dtype, cls, prod(shape), key);
else
    x = nums(data);
end
if any(strcmp(dtype, {'C64', 'C128'}))
    x = complex(cast(x(1:2:end), cls), cast(x(2:2:end), cls));
elseif strcmp(dtype, 'BOOL')
    x = x ~= 0;
else
    x = cast(x, cls);
end
a = keep_complex(mc_shaped_array(x, shape, direct, weights), any(strcmp(dtype, {'C64', 'C128'})));
end

function cls = mc_complex_class(dtype)
% the MATLAB class of a complex dtype's parts: C64 single, C128 double
cls = 'double';
if strcmp(dtype, 'C64'), cls = 'single'; end
end

function a = keep_complex(a, cplx)
% (wave 2, box job cpc1-0080) a complex array made complex again as the LAST step: GNU Octave narrows a complex value
% whose imaginary parts are all zero to real when it is indexed, reshaped or transposed (complex() alone is kept), so
% a C64 'out' of zeros reached the gateway as float32 ("out has buffer format '<f4'") and a complex input as real
% (rfft's "a is complex" refusal never met). complex(real(.), imag(.)) is the identity in MATLAB.
if ~cplx
    return;
end
if isstruct(a) && isfield(a, 'mojolearn_shaped')
    a.data = complex(real(a.data), imag(a.data));
else
    a = complex(real(a), imag(a));
end
end

function a = mc_shaped_array(x, shape, direct, weights)
if nargin < 4
    weights = false;  % (the weights are read as a vector by the gateway: their rank is never stated)
end
% row-major elements x under `shape`: X, y and sample_weight of rank 2 or less as MATLAB's own array (a rank-1 one a
% column), any other with its shape stated (mojolearn.Model.shaped)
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
    % (wave 23, box job cpc1-0095: a direct X / y of rank 2 with an extent of 1, KaplanMeierFitter's (1, 6) durations,
    % is a MATLAB vector the gateway reads as rank 1: the case's refusal "durations must be one-dimensional" was never
    % met; its rank is stated, as for every other array (the gateway reads a stated X and, since this wave, a stated y)
    if ~direct || (any(shape == 1) && ~weights)
        a = mojolearn.Model.shaped(a, shape);
    end
else
    a = mojolearn.Model.shaped(permute(reshape(x, fliplr(shape)), numel(shape):-1:1), shape);
end
end

function x = mc_fill(fill, dtype, cls, n, key)
% version 2 `fill` [mc_fill_bytes] (docs/plans/CONFORMANCE_MEMBER_CASES.md 8.2): n elements generated by the rule in
% double, each operation its own statement (no fused multiply-add), then each stored as a literal element of the
% class: a float rounded (single() rounds to nearest, as C's (float)d), an integer from its truncation (C's
% (int64_t)), a byte or a logical from the low byte, as C stores them
rule = g(fill, 'rule', '');
real_ = any(strcmp(dtype, {'F32', 'F64'}));
start = nums({g(fill, 'start', 0)});
step = nums({g(fill, 'step', 0)});
stop = nums({g(fill, 'stop', 0)});
lo = nums({g(fill, 'lo', 0)});
hi = nums({g(fill, 'hi', 0)});
vals = nums(g(fill, 'values', {}));
times = g(fill, 'times', 0);
s = g(fill, 'seed', 0);
d = 0;
if strcmp(rule, 'linspace') && n > 1
    span = stop - start;
    d = span / (n - 1);
end
v = zeros(1, n);
w = zeros(1, n);
for i = 0:n - 1  % driver-loop: over a generated array's elements (the rule's own definition, element by element)
    switch rule
        case 'arange'
            p = i * step;
            e = start + p;
        case 'linspace'
            p = i * d;
            if i == n - 1 && n > 1
                e = stop;
            else
                e = start + p;
            end
        case 'lcg'
            s = mod(48271 * s, 2147483647);  % exact in a double: below 2^47
            if real_
                u = s / 2147483647;
                span = hi - lo;
                p = span * u;
                e = lo + p;
            else
                e = fix(lo) + mod(s, fix(hi) - fix(lo) + 1);
            end
        case 'tile'
            if isempty(vals), mc_broken('array %s: its fill tile has no values', key); end
            e = vals(mod(i, numel(vals)) + 1);
        case 'repeat'
            if isempty(vals) || times < 1, mc_broken('array %s: its fill repeat has no values', key); end
            e = vals(mod(floor(i / times), numel(vals)) + 1);
        otherwise
            mc_broken('array %s: its fill could not be read (rule %s)', key, rule);
    end
    v(i + 1) = e;
    w(i + 1) = fix(e);
end
if real_
    x = cast(v, cls);
elseif any(strcmp(cls, {'uint8', 'logical'}))
    x = mod(w, 256);
else
    x = cast(w, cls);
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
% [mc_method] a method call through m.apply_method: X, y and sample_weight by name, the declared arrays and the values by
% name; its outputs by the schema's names
classes = g(call, 'classes', 0);
s = mojolearn.Model.schema_of(on.cls);
mi = mojolearn.Model.method_schema(s, method);
pnames = {};
ptypes = {};
if isfield(mi, 'param_names'), pnames = mi.param_names; end
if isfield(mi, 'param_types'), ptypes = mi.param_types; end
args = mc_values(c, g(call, 'values', {}), pnames, ptypes);
if classes > 0
    % lane del-g2 (core12): a class COUNT goes as the reserved '__classes__' keyword (lane final-adapt: of the plain fit,
    % mojolearn_member_fit, core-audit3 C1); 0, -1 (labels) and -2 (given) are the words the fit sends by itself
    args = [args, {'__classes__', int64(classes)}];
end
arrays = g(call, 'arrays', {});
% (wave 17: THE BLOCK ARRAYS BY KEY, as the Julia runner's block_items: each key once in the record's order; a key the
% record repeats (MultiLabelBinarizer's label sets, one entry 'y' per sample) or a VARIADIC declared array is the cell
% of its arrays in order. A repeated key went as repeated name-value pairs and only the last reached the call
% (lack_b2_mlb, p3prep_multilabel), and one TEXT sample's cell was read as its labels, one item each.)
variadic = {};
if isfield(mi, 'rich') && ~isempty(mi.rich) && isfield(mi.rich, 'array_variadic')
    variadic = mi.rich.array_names(logical(mi.rich.array_variadic));
end
bkeys = {};
bvals = {};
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
            key = g(a, 'key', '');
            j = find(strcmp(bkeys, key), 1);
            if isempty(j)
                bkeys{end + 1} = key; %#ok<AGROW>
                bvals{end + 1} = {v}; %#ok<AGROW>
            else
                bvals{j}{end + 1} = v; %#ok<AGROW>
            end
    end
end
for k = 1:numel(bkeys)
    items = bvals{k};
    if numel(items) == 1 && ~any(strcmp(variadic, bkeys{k}))
        items = items{1};
    end
    args = [args, {bkeys{k}, items}]; %#ok<AGROW>
end
[names, n] = mc_out_names(on.cls, method);
% (wave 33) an expectation named from an item segment ("0.0", "0") reads THE LIST FORM's root whole: the call asks ONE
% output, since several asked spread the list item k to output k (Model.m result_value) and drop the items past n
ofs = cellfun(@(e) g(e, 'of', ''), g(call, 'expect', {}), 'UniformOutput', false);
if n > 1 && any(cellfun(@(p) ischar(p) && mc_is_index(strtok(p, '.')), ofs))
    n = 1;
end
outs = cell(1, n);
[outs{1:n}] = on.model.apply_method(method, args{:});
out = struct('kind', 'answer', 'names', {names}, 'values', {outs});
if g(call, 'named_fit', false) && isstruct(outs{1}) && isscalar(outs{1})
    % lane adopt-r-matlab (core-forms B2 `named_fit`): the fit's result object, answered by the core in the fit's RESULT
    % (Model.m fit_method), its fields by their Python names and "@result_class" its class (the method data's)
    ro = rmfield(outs{1}, intersect(fieldnames(outs{1}), {'model'}));
    rnames = fieldnames(ro)';
    rvalues = struct2cell(ro)';
    if isfield(mi, 'result_class')
        rnames{end + 1} = '@result_class';
        rvalues{end + 1} = mi.result_class;
    end
    out = struct('kind', 'answer', 'names', {rnames}, 'values', {rvalues});
end
end

function state = mc_make(c, cls, construct, framework)
% [mc_make] a state struct of a model of `cls` by name (its generated class, else the base class: every estimator the
% library serves); construct values as the E records' (a position parameter given from 1; version 2 [mc_construct]:
% a state (ref), an estimator list (refs), a dict, a 1-D array, integers, texts). Version 2 `ctor`: a named
% constructor ("SCVI.load", mojolearn.Model.construct_named) makes a model of the class the core answers. Version 2
% `framework` (a containers.Map of framework, model, mode): mojolearn.Model.from_framework, of the class the core names.
if nargin < 4
    framework = [];
end
pnames = {};
ptypes = {};
if ~isa(framework, 'containers.Map')
    s = mojolearn.Model.schema_of(cls);
    if isfield(s, 'param_names'), pnames = s.param_names; end
    if isfield(s, 'param_types'), ptypes = s.param_types; end
end
pairs = cell(0, 2);
for k = 1:numel(construct)
    item = construct{k};
    param = g(item, 'param', '');
    what = sprintf('construct %s', param);
    switch g(item, 'kind', '')
        case 'estimator'
            value = mc_state_of(c, g(item, 'ref', ''), what);
        case 'estimators'
            value = mc_refs(c, g(item, 'refs', {}), g(item, 'names', {}), what);
        case 'dict'
            value = mc_dict(item);
        otherwise
            if ischar(g(item, 'value', []))
                % ({case_dir} replaced in a copy: the record is the session's cached one)
                item = mc_copy(item);
                item('value') = mc_text(item('value'));
            end
            [value, why] = stated(g(item, 'kind', ''), g(item, 'value', []), g(item, 'cols', 0));
            if ~isempty(why)
                mc_skip('MATLAB cannot pass a construct value: the value %s: %s', param, why);
            end
            if mc_is_positions(param, pnames, ptypes)
                value = mc_base1(value);
            end
    end
    pairs(end + 1, :) = {param, value}; %#ok<AGROW>
end
args = reshape(pairs.', 1, []);
if isa(framework, 'containers.Map')
    m = mojolearn.Model.from_framework(g(framework, 'framework', ''), g(framework, 'model', ''), ...
                                       g(framework, 'mode', ''), args{:});
    core = mojolearn.internal.mojolearn_mex('class', m.Handle);
    state = struct('kind', 'state', 'model', m, 'cls', core);
    return;
end
if any(cls == '.')
    a = mojolearn.Model.construct_named(cls, args);
    core = mojolearn.internal.mojolearn_mex('class', a.handle);
    state = struct('kind', 'state', 'model', mojolearn.Model.make(core, {a}), 'cls', core);
    return;
end
m = mojolearn.Model.make(cls, args);
core = mojolearn.internal.mojolearn_mex('class', m.Handle);
if ~strcmp(core, cls)
    % lane fix-convc-audit (the C runner's rule, src/capi/tests/member_cases_run.h `mc_make`): the state is of the
    % class the core answers (a named constructor's state is the class it constructs: LanguageModel(config) is a
    % Sequential, whose methods a later call names): made again by the entry's name and adopted as that class
    delete(m);
    a = mojolearn.Model.construct_named(cls, args);
    state = struct('kind', 'state', 'model', mojolearn.Model.make(core, {a}), 'cls', core);
    return;
end
state = struct('kind', 'state', 'model', m, 'cls', cls);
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

function t = mc_words_only(t)
% A refusal text without its "\n@<name>: <value>" field lines (core/refusal_fields.mojo): the words before them.
at = strfind(t, sprintf('\n@'));
if ~isempty(at)
    t = t(1:at(1) - 1);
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
% (a refusal's "\n@<name>: <value>" field lines are a mojolearn.Error's Fields under MATLAB, the message the words
% before them; audit matlab-mojo: under GNU Octave, which has no MException to extend, the gateway keeps them in the
% message. Both sides are compared as the words before their field lines, so one case text holds on both)
message = mc_words_only(want);
switch match
    case 'text'
        good = strcmp(got, want) || strcmp(mc_words_only(got), message);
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
% version 2 `contains_all`: the list's other phrases ("also") are in the words too
also = g(r, 'also', {});
for k = 1:numel(also)
    good = good && ~isempty(strfind(got, also{k}));
end
if ~good
    mc_fail(c, 'refused with got: %s | want (%s): %s', got, match, want);
end
end

function tf = mc_or_served(r)
% [mc_or_served] version 2: the refusal lets the call be served (then its expectations are checked)
tf = ~isempty(r) && isequal(g(r, 'or_served', false), true);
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
    % the same bits, of each part (lane w49-adapters, job 0104 fn40_real_sht_* call 10: typecast takes no complex value
    % (MATLAB refuses it, Octave answered two words), so a complex $a against an answer GNU Octave narrowed to real
    % (all imaginary parts zero, `mc_stated_complex`) compared one word with two and read "differs from $a")
    tf = typecast(double(real(got)), 'uint64') == typecast(double(real(want)), 'uint64') ...
         && typecast(double(imag(got)), 'uint64') == typecast(double(imag(want)), 'uint64');
elseif isinf(want)
    tf = got == want;
else
    tf = abs(got - want) <= tol + rtol * abs(want);
end
end

function tf = mc_same_shape(got, want)
% MATLAB's size against an expected shape: [] a 1 x 1, [n] n x 1 or 1 x n, a higher rank with trailing ones dropped
% (version 2 `shape_any`: an expected extent -1 matches any)
same = @(a, b) numel(a) == numel(b) && all(b < 0 | a == b);
if numel(want) == 0
    tf = isequal(got, [1 1]);
elseif numel(want) == 1
    tf = numel(got) == 2 && ((got(2) == 1 && same(got(1), want)) || (got(1) == 1 && same(got(2), want)));
else
    while numel(want) > 2 && want(end) == 1
        want(end) = [];
    end
    tf = same(got, want);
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
if isequal(g(x, 'absent', false), true)
    % version 2 `absent`: the call answers no output of that name
    if ~isempty(mc_read(c, s, of, true))
        mc_fail(c, '%s: answered, expected absent', what);
    end
    return;
end
f = mc_read(c, s, of);
if isempty(f)
    return;
end
if isKey(x, 'dtype') && any(strcmp(x('dtype'), {'C64', 'C128'})) && exist('OCTAVE_VERSION', 'builtin') > 0 && ...
        isnumeric(f.raw) && isreal(f.raw) && strcmp(class(f.raw), mc_complex_class(x('dtype')))
    % (wave 27: an output stated C64 / C128 that GNU Octave narrowed to real, `keep_complex`'s note, made complex again
    % before the comparison. A directly named output was already made complex in the answer by `mc_stated_complex`,
    % wave 32, so this meets only an output read through a nested path)
    f = mc_field(keep_complex(f.raw, true));
end
if exist('OCTAVE_VERSION', 'builtin') > 0 && isnumeric(f.raw) && isreal(f.raw) && ...
        (isKey(x, 'same_as') || isKey(x, 'differs_from'))
    % (lane w51-adapters, job 0105 fn40_real_sht_* call 10 "its output differs from $a": the second __call__'s answer,
    % which no expectation states C64, came back narrowed to real by GNU Octave (all imaginary parts 0 for a constant
    % field) while $a, stated C64 at call 9, was made complex by `mc_stated_complex`: N real values against 2N parts, so
    % the counts differed before any word was compared (w49's per-part bits compare never ran). The answer is made
    % complex again when the output it is compared with is complex of its class)
    if isKey(x, 'same_as'), ref = x('same_as'); else, ref = x('differs_from'); end
    gf = mc_read_ref(c, ref);
    if ~isempty(gf) && any(strcmp(gf.dtype, {'C64', 'C128'})) && strcmp(class(f.raw), mc_complex_class(gf.dtype))
        f = mc_field(keep_complex(f.raw, true));
    end
end
% (wave 17, matlab.log sets / bioequivalent / converged: a U8 field of 0 / 1, Python's bool array, is a MATLAB logical
% array, the gateway's one form of a U8 and a BOOL field (mojolearn_mex.c ml_result_field): its class 'logical' is the
% expected 'U8' as much as 'BOOL'; every other dtype is compared exactly)
if isKey(x, 'dtype') && ~strcmp(f.dtype, x('dtype')) && ~(strcmp(f.dtype, 'BOOL') && strcmp(x('dtype'), 'U8'))
    mc_fail(c, '%s: dtype %s, expected %s', what, f.dtype, x('dtype'));
end
if isKey(x, 'shape') && ~mc_same_shape(f.shape, nums(x('shape')))
    mc_fail(c, '%s: shape %s differs from the expected shape %s', what, mat2str(f.shape), mat2str(nums(x('shape'))));
end
if f.has_texts && (isKey(x, 'at') || isKey(x, 'count'))
    % lane fix-convc-audit (the C runner's TEXT rules, src/capi/tests/member_cases_run.h): a TEXT output's values are
    % its texts, never a numeric view, which a TEXT field does not have: `count` counts them, `at` selects them (from 0)
    % for `text` (WaveletPacket.get_level's paths, woe_binning's dtype)
    if isKey(x, 'count') && numel(f.texts) ~= x('count')
        mc_fail(c, '%s: %d elements, expected %d', what, numel(f.texts), x('count'));
    end
    if isKey(x, 'at')
        ats = nums(x('at'));
        for k = ats(:).'
            if k < 0 || k >= numel(f.texts)
                mc_fail(c, '%s: value %d is outside its text', what, k);
            elseif isKey(x, 'text') && ~strcmp(f.texts{k + 1}, mc_text(x('text')))
                mc_fail(c, '%s[%d]: text got: %s | want: %s', what, k, f.texts{k + 1}, mc_text(x('text')));
            end
        end
        return;
    end
end
if isKey(x, 'text') && (~f.has_texts || isempty(f.texts) || ~strcmp(f.texts{1}, mc_text(x('text'))))
    % (version 2 `case_dir_expect`: {case_dir} replaced in the expected text and phrases)
    got = '(no text)';
    if f.has_texts && ~isempty(f.texts), got = f.texts{1}; end
    mc_fail(c, '%s: text got: %s | want: %s', what, got, mc_text(x('text')));
end
words = {'contains', 'not_contains'};
for w = 1:2
    if ~isKey(x, words{w}), continue; end
    t = '';
    if f.has_texts
        t = [strjoin(reshape(f.texts, 1, []), char(10)) char(10)];
    end
    phrases = cellfun(@mc_text, x(words{w}), 'UniformOutput', false);
    for p = 1:numel(phrases)
        has = f.has_texts && ~isempty(strfind(t, phrases{p}));
        if has == (w == 2)
            held = 'lacks';
            if w == 2, held = 'holds'; end
            mc_fail(c, '%s: the text %s "%s": %s', what, held, phrases{p}, t(1:min(600, numel(t))));
        end
    end
end
w = mc_view_of(c, f, x, '', what);
if isempty(w)
    return;
end
v = w.v;
n = numel(v);
if isKey(x, 'values')
    want = nums(x('values'));
    if shift
        want(want >= 0) = want(want >= 0) + 1;
    end
    if n ~= numel(want)
        mc_fail(c, '%s: %d elements, expected %d', what, n, numel(want));
    end
    for i = 1:min(n, numel(want))
        if ~mc_close(v(i), want(i), tol, rtol, absolute)
            mc_fail(c, '%s[%d] = %.17g, expected %.17g (tolerance %g, rtol %g)', what, i - 1, v(i), want(i), ...
                    tol, rtol);
        end
    end
end
if isKey(x, 'bits')
    % version 2 `bits`: the selected elements' stored words (a complex output: its parts), as stored in their class
    words = x('bits');
    if n ~= numel(words)
        mc_fail(c, '%s: %d elements, expected %d words', what, n, numel(words));
    end
    for i = 1:min(n, numel(words))
        k = w.idx(i) + 1;
        good = ~isempty(f.stored) && k <= numel(f.stored) && strcmpi(mc_stored_word(f.stored(k)), words{i});
        if ~good
            mc_fail(c, '%s[%d]: stored word differs from %s', what, i - 1, words{i});
        end
    end
end
words = {'same_as', 'differs_from'};
for r = 1:2
    if ~isKey(x, words{r}), continue; end
    differ = r == 2;
    rel = 'differs from';
    if differ, rel = 'is the same as'; end
    if f.has_texts && ~isKey(x, 'ref_apply') && ~isKey(x, 'at')
        % a TEXT output against another: value for value
        gf = mc_read_ref(c, x(words{r}));
        if isempty(gf), continue; end
        same = gf.has_texts && isequal(f.texts, gf.texts);
        if same == differ
            mc_fail(c, '%s %s %s', what, rel, x(words{r}));
        end
        continue;
    end
    o = mc_other_side(c, x, x(words{r}), what);
    if isempty(o), continue; end
    m = max(n, numel(o.v));
    same = numel(o.v) == n || numel(o.v) == 1 || n == 1;
    for i = 1:m
        if ~same, break; end
        if differ
            same = mc_close(v(min(i, n)), o.v(min(i, numel(o.v))), 0, 0, absolute);
        else
            same = mc_close(v(min(i, n)), o.v(min(i, numel(o.v))), tol, rtol, absolute);
        end
    end
    if same == differ
        mc_fail(c, '%s %s %s', what, rel, x(words{r}));
    end
end
words = {'less_than', 'at_most', 'ratio_to'};
for r = 1:3
    % version 2 relations: less_than (<), at_most (<= + tolerance), ratio_to (got / other = ratio)
    if ~isKey(x, words{r}), continue; end
    o = mc_other_side(c, x, x(words{r}), what);
    if isempty(o), continue; end
    if numel(o.v) ~= n && numel(o.v) ~= 1 && n ~= 1
        mc_fail(c, '%s: %d elements against %s''s %d', what, n, x(words{r}), numel(o.v));
        continue;
    end
    ratio = nums({g(x, 'ratio', 0)});
    for i = 1:max(n, numel(o.v))
        a = v(min(i, n));
        b = o.v(min(i, numel(o.v)));
        switch r
            case 1
                good = a < b;
            case 2
                good = a <= b + tol;
            otherwise
                good = abs(a / b - ratio) <= tol + rtol * abs(ratio);
        end
        if ~good
            mc_fail(c, '%s[%d] = %.17g is not %s %s (%.17g)', what, i - 1, a, words{r}, x(words{r}), b);
            break;
        end
    end
end
if isKey(x, 'finite')
    i = find(~isfinite(v), 1);
    if ~isempty(i)
        mc_fail(c, '%s[%d] = %g is not finite', what, i - 1, v(i));
    end
end
if isequal(g(x, 'nan', false), true)
    i = find(~isnan(v), 1);
    if ~isempty(i)
        mc_fail(c, '%s[%d] = %.17g is not NaN', what, i - 1, v(i));
    end
end
if ~f.has_texts && isKey(x, 'count') && n ~= x('count')
    mc_fail(c, '%s: %d elements, expected %d', what, n, x('count'));
end
if isequal(g(x, 'distinct', false), true)
    eq = bsxfun(@eq, v(:), v(:).');
    eq = triu(eq, 1);
    [i, j] = find(eq, 1);
    if ~isempty(i)
        mc_fail(c, '%s[%d] = %s[%d] = %.17g: not distinct', what, i - 1, what, j - 1, v(i));
    end
end
if isKey(x, 'partition')
    % the same grouping as the labels: equal here iff equal there (labels up to renaming)
    labels = nums(x('partition'));
    if shift
        labels(labels >= 0) = labels(labels >= 0) + 1;
    end
    if n ~= numel(labels)
        mc_fail(c, '%s: %d elements, the partition %d', what, n, numel(labels));
    else
        here_ = bsxfun(@eq, v(:), v(:).');
        there = bsxfun(@eq, labels(:), labels(:).');
        [i, j] = find(triu(here_ ~= there, 1), 1);
        if ~isempty(i)
            together = {'apart', 'together'};
            mc_fail(c, '%s: elements %d and %d are %s, the partition has them %s', what, i - 1, j - 1, ...
                    together{here_(i, j) + 1}, together{there(i, j) + 1});
        end
    end
end
if isKey(x, 'range')
    range = nums(x('range'));
    if shift
        % (wave 17: a positions output's range is from 1 too, as its values and partition: fn444's [0, 4999] and
        % scrublet's [0, 119] failed on the last position, 5000 / 120)
        range(range >= 0) = range(range >= 0) + 1;
    end
    i = find(~(v >= range(1) & v <= range(2)), 1);
    if ~isempty(i)
        mc_fail(c, '%s[%d] = %.17g is outside [%g, %g]', what, i - 1, v(i), range(1), range(2));
    end
end
if isKey(x, 'rows_sum')
    want = nums({x('rows_sum')});
    % (rank 2: each row; MATLAB holds a rank-1 output as n x 1, so an n x 1 or 1 x n answer is summed whole; a
    % selection or a reduction is summed whole too, as C's)
    rows = 1;
    if numel(f.shape) == 2 && all(f.shape > 1) && n == numel(f.values)
        rows = f.shape(1);
    end
    cols = 0;
    if rows > 0 && n > 0, cols = floor(n / rows); end
    for i = 1:rows
        total = 0;
        for j = 1:cols
            total = total + v((i - 1) * cols + j);
        end
        if ~(abs(total - want) <= tol + rtol * abs(want))
            mc_fail(c, '%s row %d sums to %.17g, expected %g (tolerance %g, rtol %g)', what, i - 1, total, want, ...
                    tol, rtol);
        end
    end
end
if isKey(x, 'monotone') && n > 1
    up = strcmp(x('monotone'), 'up');
    d = diff(v);
    if up
        i = find(d < 0, 1);
    else
        i = find(d > 0, 1);
    end
    if ~isempty(i)
        mc_fail(c, '%s is not monotone %s at %d', what, x('monotone'), i);
    end
end
words = {'in_set', 'not_in'};
for r = 1:2
    % in_set: every element is one of these; not_in (version 2): none is
    if ~isKey(x, words{r}), continue; end
    negate = r == 2;
    pool = nums(x(words{r}));
    if shift
        pool(pool >= 0) = pool(pool >= 0) + 1;
    end
    for i = 1:n
        found = false;
        for j = 1:numel(pool)
            if mc_close(v(i), pool(j), tol, rtol, absolute)
                found = true;
                break;
            end
        end
        if found == negate
            held = 'in none of';
            if negate, held = 'one of'; end
            mc_fail(c, '%s[%d] = %.17g is %s the expected values', what, i - 1, v(i), held);
            break;
        end
    end
end
end

function w = mc_view_of(c, f, x, prefix, what)
% [mc_view_of] version 2: the view of field f under the expectation's `<prefix>at / row / col / apply` (prefix '' or
% 'ref_'): struct v (a column), rows, cols, idx (each element's 0-based flat index in the output, row-major); rows x cols
% a rank-2 output's extents, else rows the first axis and cols the rest (MATLAB's n x 1 of a rank-1 output: cols 1).
% [] (recorded) when an index is outside the output.
n = numel(f.values);
rows = n;
if ~isempty(f.shape) && f.shape(1) > 0
    rows = f.shape(1);
end
cols = 1;
if rows > 0
    cols = max(floor(n / rows), 1);
end
w = struct('v', reshape(f.values, [], 1), 'rows', rows, 'cols', cols, 'idx', (0:n - 1).');
has_at = isKey(x, [prefix 'at']);
has_row = isKey(x, [prefix 'row']);
has_col = isKey(x, [prefix 'col']);
if has_at || has_row || has_col
    rr = 0;
    cc = 0;
    if has_row, rr = x([prefix 'row']); end
    if has_col, cc = x([prefix 'col']); end
    if rr < 0, rr = rr + w.rows; end
    if cc < 0, cc = cc + w.cols; end
    if (has_row && (rr < 0 || rr >= w.rows)) || (has_col && (cc < 0 || cc >= w.cols))
        mc_fail(c, '%s: %srow / %scol outside its %d x %d', what, prefix, prefix, w.rows, w.cols);
        w = [];
        return;
    end
    if has_at
        idx = nums(x([prefix 'at'])).';
        idx(idx < 0) = idx(idx < 0) + n;
    elseif has_row && has_col
        idx = rr * w.cols + cc;
    elseif has_row
        idx = rr * w.cols + (0:w.cols - 1).';
    else
        idx = (0:w.rows - 1).' * w.cols + cc;
    end
    bad = find(idx < 0 | idx >= n, 1);
    if ~isempty(bad)
        mc_fail(c, '%s: element %d is outside its %d', what, idx(bad), n);
        w = [];
        return;
    end
    w = struct('v', w.v(idx + 1), 'rows', numel(idx), 'cols', 1, 'idx', idx);
end
apply = g(x, [prefix 'apply'], '');
if isempty(apply)
    return;
end
switch apply
    case 'exp'
        w.v = exp(w.v);
    case 'log'
        w.v = log(w.v);
        w.v(imag(w.v) ~= 0) = NaN;  % (a negative element: NaN, as C's libm; MATLAB's log answers a complex)
        w.v = real(w.v);
    case 'sqrt'
        w.v = sqrt(w.v);
        w.v(imag(w.v) ~= 0) = NaN;
        w.v = real(w.v);
    case 'neg'
        w.v = -w.v;
    case 'abs'
        w.v = abs(w.v);
    case 'sort_rows'
        m = reshape(w.v, w.cols, w.rows);
        w.v = reshape(sort(m, 1), [], 1);
    case 'transpose'
        m = reshape(w.v, w.cols, w.rows);  % (column j of m is row j of the output)
        w.v = reshape(m.', [], 1);
        t = w.rows;
        w.rows = w.cols;
        w.cols = t;
    otherwise
        % the reductions: one element (sum, mean, count, count_nonzero) or one a row (sum_rows, argmax_rows), summed
        % in order as C's
        per_row = any(strcmp(apply, {'sum_rows', 'argmax_rows'}));
        if per_row
            m = w.rows;
            span = w.cols;
        else
            m = 1;
            span = numel(w.v);
        end
        out = zeros(m, 1);
        for i = 1:m
            p = w.v((i - 1) * span + (1:span));
            acc = 0;
            best = 1;
            for j = 1:span
                if strcmp(apply, 'argmax_rows')
                    if p(j) > p(best), best = j; end
                elseif strcmp(apply, 'count_nonzero')
                    acc = acc + double(p(j) ~= 0);
                else
                    acc = acc + p(j);
                end
            end
            switch apply
                case 'argmax_rows'
                    out(i) = best - 1;
                case 'count'
                    out(i) = span;
                case 'mean'
                    if span > 0
                        out(i) = acc / span;
                    else
                        out(i) = NaN;
                    end
                otherwise
                    out(i) = acc;
            end
        end
        w = struct('v', out, 'rows', m, 'cols', 1, 'idx', (0:m - 1).');
end
end

function o = mc_other_side(c, x, ref, what)
% [mc_other_side] version 2: the other side of a relation: the reference read, its ref_* view, then ref_scale /
% ref_shift and ref_plus / ref_minus element by element (a one-element side broadcast); [] (recorded) on a problem
o = [];
gf = mc_read_ref(c, ref);
if isempty(gf), return; end
o = mc_view_of(c, gf, x, 'ref_', what);
if isempty(o), return; end
if isKey(x, 'ref_scale')
    o.v = nums({x('ref_scale')}) * o.v;
end
if isKey(x, 'ref_shift')
    o.v = o.v + nums({x('ref_shift')});
end
keys_ = {'ref_plus', 'ref_minus'};
for k = 1:2
    if ~isKey(x, keys_{k}), continue; end
    h = mc_read_ref(c, x(keys_{k}));
    if isempty(h)
        o = [];
        return;
    end
    if numel(h.values) ~= numel(o.v) && numel(h.values) ~= 1
        mc_fail(c, '%s: %s holds %d elements, the other side %d', what, x(keys_{k}), numel(h.values), numel(o.v));
        o = [];
        return;
    end
    hv = reshape(h.values, [], 1);
    if k == 1
        o.v = o.v + hv;
    else
        o.v = o.v - hv;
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
if ~any(strcmp(op, {'make', 'load', 'function', 'state_load'})) && (~isstruct(on) || ~strcmp(on.kind, 'state'))
    mc_fail(c, 'on %s: no such state (refused, or never made)', on_name);
    return;
end
switch op
    case 'method'
        [answer, err] = mc_try(@() mc_method(c, on, name, call));
    case 'present'
        [answer, err] = mc_try(@() mc_present(c, on, name));
    case 'get_params'
        [answer, err] = mc_try(@() mc_get_params(on, name));
    case 'closed'
        [answer, err] = mc_try(@() mc_closed(on));
    case 'items_refuse'
        [answer, err] = mc_try(@() struct('kind', 'fields', 'names', {{'items'}}, 'values', ...
            {{mojolearn.internal.mojolearn_mex('attribute_items', on.model.Handle, on.cls, name)}}));
    case 'state_save'
        [answer, err] = mc_try(@() mc_state_save(on));
    case 'state_load'
        if ~isstruct(blob) || ~isfield(blob, 'blob')
            mc_fail(c, 'state_load %s: no saved blob (the state_save refused, or never made)', on_name);
            return;
        end
        [answer, err] = mc_try(@() mc_state_load(blob));
    case 'attribute_cm'
        % (core-forms B6: m.attribute reads a rank-3 attribute column-major from the core, MATLAB's own order)
        [answer, err] = mc_try(@() struct('kind', 'fields', 'names', {{name}}, 'values', {{on.model.attribute(name)}}));
    case 'attribute'
        [answer, err] = mc_try(@() struct('kind', 'fields', 'names', {{name}}, 'values', {{on.model.attribute(name)}}));
    case 'digest'
        [answer, err] = mc_try(@() struct('kind', 'fields', 'names', {{'digest'}}, ...
                                          'values', {{on.model.fitted_digest()}}));
    case 'training_digest'
        [answer, err] = mc_try(@() struct('kind', 'fields', 'names', {{'digest'}}, ...
                                          'values', {{on.model.training_digest()}}));
    case 'get_param'
        [answer, err] = mc_try(@() mc_get_param(on, name));
    case 'function'
        [answer, err] = mc_try(@() mc_public_function(c, name, call));
    case 'result'
        [answer, err] = mc_try(@() mc_result(c, on, name));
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
        % (lane thin9-g2: a framework make through mojolearn.Model.from_framework; was SKIPPED, no gateway command)
        [answer, err] = mc_try(@() mc_make(c, name, g(call, 'construct', {}), g(call, 'framework', [])));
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
if isempty(err) && mc_or_served(refusal)
    refusal = [];  % version 2: served, so checked
end
if ~isempty(refusal)
    mc_check_refusal(c, err, refusal);
elseif ~isempty(err)
    what = name;
    if isempty(what), what = op; end
    mc_fail(c, '%s refused: %s', what, err.message);
else
    expect = g(call, 'expect', {});
    answer = mc_stated_complex(answer, expect);
    for k = 1:numel(expect)
        mc_expect(c, answer, expect{k});
    end
    if isKey(call, 'states')
        mc_take_states(c, answer, call('states'));  % version 2
    end
end
% any other answer is kept under `as` (an input or a reference of later calls)
if isstruct(answer) && ~strcmp(answer.kind, 'state') && ~isempty(as) && isempty(err) && isempty(refusal)
    slots(as) = answer;
end
end

function s = mc_stated_complex(s, expect)
% (wave 27, matlab.log fn681 stft of a zero signal: GNU Octave narrows a complex answer whose imaginary parts are all
% zero to real as the MEX returns it, `keep_complex`'s note.) An output an expectation states C64 / C128 is made complex
% again here, once, before it is compared AND (wave 32) before the answer is kept under `as`, so a later call given it
% (istft of $s.Zxx, which refused the narrowed real) gets the complex array the core wrote. MATLAB keeps it complex.
if exist('OCTAVE_VERSION', 'builtin') == 0 || ~isstruct(s) || ~isfield(s, 'values') || ~isfield(s, 'names')
    return;
end
for k = 1:numel(expect)  % small-loop(a call's few expectations)
    x = expect{k};
    if ~isKey(x, 'dtype') || ~any(strcmp(x('dtype'), {'C64', 'C128'}))
        continue;
    end
    of = g(x, 'of', '');
    j = find(strcmp(s.names, of), 1);
    if isempty(j) && isempty(of) && numel(s.values) == 1
        j = 1;
    end
    if isempty(j) || j > numel(s.values)
        continue;
    end
    v = s.values{j};
    if isnumeric(v) && isreal(v) && strcmp(class(v), mc_complex_class(x('dtype')))
        s.values{j} = keep_complex(v, true);
    end
end
end

function out = mc_public_function(c, path, call)
% version 2 `function` [mc_function]: a public function by path through mojolearn.Model.call_function_all (what every
% generated function file calls): every array by its key (an array list's repeated key once per item), the values by
% name (a value of a position parameter from 1); its outputs by name
entry = mojolearn.internal.ml_function_spec(path);
if isempty(entry)
    mc_skip('function %s is not offered by the MATLAB functions (capi/mojolearn_api.json)', path);
end
pnames = {};
ptypes = {};
if isfield(entry.spec, 'param_names'), pnames = entry.spec.param_names; end
if isfield(entry.spec, 'param_types'), ptypes = entry.spec.param_types; end
args = {};
arrays = g(call, 'arrays', {});
for k = 1:numel(arrays)
    args = [args, {g(arrays{k}, 'key', ''), mc_array(c, arrays{k})}]; %#ok<AGROW>
end
args = [args, mc_values(c, g(call, 'values', {}), pnames, ptypes)];
[names, outs] = mojolearn.Model.call_function_all(path, entry.spec, args{:});
out = struct('kind', 'answer', 'names', {names}, 'values', {outs});
end

function out = mc_result(c, on, name)
% version 2 `result`: a handle attribute's answer through the gateway's 'present' (lane adopt-r-matlab, core-forms B1:
% mojolearn_estimator_present, what m.attribute reads a state attribute with; was its 'attribute_states', deleted): its
% states adopted as models (deleted at the case's end), answered as the RESULT's fields (the attribute's name: the
% handles; 'family': their families) beside the models
r = mojolearn.internal.mojolearn_mex('present', on.model.Handle, name);
if ~isfield(r, 'ml_states')
    % audit r8-core: a RESULT of fields, no states (a multi-output classes_, MultiOutputClassifier's: the items "0",
    % "1", CONFORMANCE_MEMBER_CASES.md section 5) answers its fields by the core's names, as the C runner reads them
    % (was refused here as broken)
    out = struct('kind', 'fields', 'names', {r.names}, ...
                 'values', {cellfun(@(v) mojolearn.Model.adopt_field(v), r.values, 'UniformOutput', false)});
    return;
end
hs = r.ml_states;
fams = r.families;
classes = r.classes;
models = cell(1, numel(hs));
for k = 1:numel(hs)
    models{k} = mojolearn.Model.adopt(hs(k), fams(k), classes{k}, true);
end
c('owned') = [c('owned'), models];
out = struct('kind', 'answer', 'names', {{name, 'family'}}, 'values', {{double(hs(:)), double(fams(:))}}, ...
             'models', {models});
end

% lane adopt-r-matlab (the core-forms words, src/capi/tests/member_cases_core_forms.json; the C runner's
% member_cases_run.h is the model):
function out = mc_present(c, on, name)
% `present`: an attribute's answer whole through the gateway's 'present' (mojolearn_estimator_present), read by the one
% nested reader; an answer of states adopted as models (deleted at the case's end)
r = mojolearn.internal.mojolearn_mex('present', on.model.Handle, name, 0);
if isfield(r, 'ml_states')
    models = arrayfun(@(k) mojolearn.Model.adopt(r.ml_states(k), r.families(k), r.classes{k}, true), ...
                      1:numel(r.ml_states), 'UniformOutput', false);
    c('owned') = [c('owned'), models];
    out = struct('kind', 'answer', 'names', {{name}}, 'values', {{models}});
    return;
end
v = mojolearn.Model.read_result(r.names, r.values, r);
if isstruct(v) && isscalar(v)
    out = struct('kind', 'fields', 'names', {fieldnames(v)'}, 'values', {struct2cell(v)'});
else
    out = struct('kind', 'fields', 'names', {{name}}, 'values', {{v}});
end
end

function out = mc_get_params(on, deep)
% `get_params`: get_params(deep) whole (the gateway's 'get_params', mojolearn_estimator_get_params), a mapping by key;
% name "deep" asks deep = true
r = mojolearn.internal.mojolearn_mex('get_params', on.model.Handle, double(strcmp(deep, 'deep')));
r.ml_form(1) = 1;
v = mojolearn.Model.read_result(r.names, r.values, r);
if ~isstruct(v), v = struct(); end
out = struct('kind', 'fields', 'names', {fieldnames(v)'}, 'values', {struct2cell(v)'});
end

function out = mc_closed(on)
% `closed`: the class's closed words as the core raises them (the gateway's 'closed': mojolearn_estimator_closed_text as
% a refusal, raised from its parts): kind (the identifier's class word), message and text
try
    mojolearn.internal.mojolearn_mex('closed', on.cls);
    error('mojolearn_test:fail', 'the closed words were not raised');
catch err
    if strcmp(err.identifier, 'mojolearn_test:fail'), rethrow(err); end
    kind = regexprep(err.identifier, '^mojolearn:', '');
    out = struct('kind', 'fields', 'names', {{'kind', 'message', 'text'}}, ...
                 'values', {{kind, err.message, err.message}});
end
end

function out = mc_state_save(on)
% `state_save`: the state blob (the gateway's 'state_save') and the class it holds ('state_class', mojolearn_state_class)
bytes = mojolearn.internal.mojolearn_mex('state_save', on.model.Handle, on.model.Family);
out = struct('kind', 'fields', 'names', {{'class', 'length'}}, ...
             'values', {{mojolearn.internal.mojolearn_mex('state_class', bytes), double(numel(bytes))}}, 'blob', bytes);
end

function out = mc_state_load(saved)
% `state_load`: a state back from a state_save's blob with no class expected (the gateway's 'state_load', ''), a model
% of the class the core names for it
[h, f] = mojolearn.internal.mojolearn_mex('state_load', saved.blob, '');
cls = mojolearn.internal.mojolearn_mex('class', h);
out = struct('kind', 'state', 'model', mojolearn.Model.adopt(h, f, cls, true), 'cls', cls);
end

function out = mc_get_param(on, key)
% version 2 `get_param`: get_params()[key] through the gateway's get_param: kind, number, integer, handle and text,
% read back from the value MATLAB holds; `kind` is the core's word, the gateway's second output (lane thin9-g2: it was
% SKIPPED for a whole double or an array value, which the gateway answers alike for two kinds).
[v, kind] = mojolearn.internal.mojolearn_mex('get_param', on.model.Handle, key);
number = 0;
integer = 0;
handle = 0;
text = '';
unknown = cell(0, 2);
if islogical(v) && isscalar(v)
    number = double(v);
    integer = double(v);
elseif ischar(v)
    text = v;
elseif isstruct(v) && isfield(v, 'ml_estimator')
    handle = double(v.ml_estimator);
elseif (isa(v, 'int64') || isa(v, 'double')) && isscalar(v)
    number = double(v);
    if kind == 0  % MOJOLEARN_VALUE_INT
        integer = double(v);
    end
end
out = struct('kind', 'fields', 'names', {{'kind', 'number', 'integer', 'handle', 'text'}}, ...
             'values', {{kind, number, integer, handle, text}}, 'unknown', {unknown});
end

function mc_take_states(c, answer, list)
% [mc_take_states] version 2 `states`: each {of, at, as} of the call's answer taken as a state of the case: a RESULT's
% model; a model (or a cell of them) the adapter answered; else the output's int64 words: with a 'family' output
% handle = of[at], family = family[at]; else the pairs family = of[2 at], handle = of[2 at + 1], adopted as a model of
% the class the core answers
slots = c('slots');
for k = 1:numel(list)
    t = list{k};
    of = g(t, 'of', '');
    at = g(t, 'at', 0);
    as = g(t, 'as', '');
    if isfield(answer, 'models') && strcmp(of, answer.names{1}) && at < numel(answer.models)
        m = answer.models{at + 1};
        owned = c('owned');
        % (wave 23, box job cpc1-0095, 4 member cases: isequal of two models compares their properties, and Octave reads
        % every Dependent property to do it, each an attribute of the core: a nested tree's fit_loop_ and a nested
        % NaiveBayes / Gp state's fitted shape were refused, "the runner could not make the call"; a model is its state
        % handle, compared as that number)
        c('owned') = owned(~cellfun(@(e) isa(e, 'mojolearn.Model') && isequal(e.Handle, m.Handle), owned));
        slots(as) = struct('kind', 'state', 'model', m, 'cls', m.Estimator);
        continue;
    end
    j = find(strcmp(answer.names, of), 1);
    if isempty(j)
        mc_fail(c, 'states: the call answers no output %s', of);
        continue;
    end
    raw = answer.values{j};
    if isa(raw, 'mojolearn.Model') && at < numel(raw)
        slots(as) = struct('kind', 'state', 'model', raw(at + 1), 'cls', raw(at + 1).Estimator);
        continue;
    elseif iscell(raw) && at < numel(raw) && isa(raw{at + 1}, 'mojolearn.Model')
        slots(as) = struct('kind', 'state', 'model', raw{at + 1}, 'cls', raw{at + 1}.Estimator);
        continue;
    end
    f = mc_field(raw);
    words = f.stored;
    if isempty(words), words = f.values; end
    words = int64(words);
    fam = [];
    jf = find(strcmp(answer.names, 'family'), 1);
    if ~isempty(jf), fam = int64(answer.values{jf}); end
    state = int64(0);
    family = int64(-1);
    if ~isempty(fam) && at < numel(words) && at < numel(fam)
        state = words(at + 1);
        family = fam(at + 1);
    elseif isempty(fam) && 2 * at + 1 < numel(words)
        family = words(2 * at + 1);
        state = words(2 * at + 2);
    elseif isempty(fam) && at == 0 && numel(words) == 1
        % lane matlab-mojo (the C runner's rule, audit fix-conv-ab): one scalar handle (a function's state output the
        % adapter did not adopt) is taken only from an exact int64, never a number read through a double, and only when
        % it is a live state (it answers its class); its family is that of its class
        if ~isa(raw, 'int64')
            mc_fail(c, 'states: %s is a %s scalar, not an exact int64 state handle', of, class(raw));
            continue;
        end
        state = words(1);
        [cls, err] = mc_try(@() mojolearn.internal.mojolearn_mex('class', state));
        if ~isempty(err) || isempty(cls)
            mc_fail(c, 'states: %s = %d is not a live state handle (no class)', of, state);
            continue;
        end
        d = mojolearn.internal.mojolearn_mex('describe', cls);
        family = int64(d(1));
    end
    if state == 0
        mc_fail(c, 'states: %s holds no state at %d', of, at);
        continue;
    end
    cls = mojolearn.internal.mojolearn_mex('class', state);
    slots(as) = struct('kind', 'state', 'model', mojolearn.Model.adopt(state, family, cls, true), 'cls', cls);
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
    hex = g(files{k}, 'hex', []);
    if ischar(hex)
        fid = fopen(path, 'w');  % (version 2 `hex`: the file's bytes)
    else
        fid = fopen(path, 'w', 'n', 'UTF-8');
    end
    if fid < 0
        mc_fail(c, 'the case''s file %s could not be written', path);
        ok = false;
        return;
    end
    if ischar(hex)
        fwrite(fid, uint8(hex2dec(reshape(hex, 2, []).')), 'uint8');
    else
        fwrite(fid, g(files{k}, 'text', ''), 'char');
    end
    fclose(fid);
end
end

function mc_case_free(c)
% every model the case made deleted once (its core state freed), as mc_case_free frees them
slots = c('slots');
names = keys(slots);
for k = 1:numel(names)
    s = slots(names{k});
    if isstruct(s) && strcmp(s.kind, 'state') && isa(s.model, 'mojolearn.Model') && model_is_live(s.model)
        delete(s.model);
    end
end
if ~isempty(names)
    remove(slots, names);
end
% (version 2: a RESULT's models no call took as a state)
owned = c('owned');
for k = 1:numel(owned)
    if isa(owned{k}, 'mojolearn.Model') && model_is_live(owned{k})
        delete(owned{k});
    end
end
c('owned') = {};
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

function [v, why] = stated(kind, value, cols)
% matlab_template.stated_m, at run time (plan.stated_value then MATLAB's form): an int an int64, a whole float
% mojolearn.Model.as_float (else the gateway reads it by the parameter's type), a tuple / integers / array of one element
% and a matrix of one row or column with their rank stated (mojolearn.Model.shaped). `cols` (optional): an array value's
% stated width, the record's "cols" (wave 23, box job cpc1-0095: SVGP's inducing_points of 0 x 3, "value": [] with
% "cols": 3, went as an empty vector and the core answered "must be 2-D, got 1-D shape (0,)", not its emptiness refusal)
v = [];
why = '';
if nargin >= 3 && strcmp(kind, 'array') && cols > 0 && isempty(value)
    v = mojolearn.Model.shaped(zeros(0, cols), [0, cols]);
    return;
end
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
        % (wave 23, box job cpc1-0095: a float the record states is Python's float, typed, every value; an untyped
        % double is also read as the list of it where the parameter takes a list, so MinMaxScaler(feature_range=0.5)
        % met "feature_range must contain two numeric endpoints", not the scalar's refusal the case states. Was: only a
        % whole float typed)
        v = mojolearn.Model.as_float(double(value));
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
    [v, w] = stated(g(c, 'kind', ''), g(c, 'value', []), g(c, 'cols', 0));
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
if isempty(pkg)
    % (wave 10, box job cpc1-0089: Octave's which() does not resolve a package-qualified class name and answers '',
    % so dir() listed this tests folder, no classdef was found, every one of the 225 estimator records was SKIPPED
    % "not offered" and no class file's parse error was read: the package folder beside this file instead)
    pkg = fullfile(fileparts(fileparts(mfilename('fullpath'))), '+mojolearn');
end
files = dir(fullfile(pkg, '*.m'));
offered = {};
unloadable = cell(0, 2);
octave = exist('OCTAVE_VERSION', 'builtin') > 0;
for k = 1:numel(files)
    n = files(k).name(1:end - 2);
    % (wave 17, matlab.log 'Error: class not found: MException': +mojolearn/Error.m is the hand-written refusal class,
    % MATLAB's alone (an MException subclass; mojolearn_mex.c never makes it under Octave, whose MException is no
    % classdef), no generated estimator class, as Model is not)
    % (wave 23, box job cpc1-0095: Windows.m, the hand-written lazy split iterator, was listed as a generated class with
    % no case; a generated class file carries the generator's mark, every hand-written one (Model, Error, Tensor,
    % Windows) does not, so the list is read from the mark, never kept by name)
    if isempty(strfind(fileread(fullfile(pkg, files(k).name)), 'GENERATED by tools/ops/gen_adapters.py'))
        continue;
    end
    if ~octave
        if exist(['mojolearn.' n], 'class') == 8
            offered{end + 1} = n; %#ok<AGROW>
        end
        continue;
    end
    % (wave 2, box job cpc1-0080: every one of the 225 estimator records was SKIPPED "not offered" under GNU Octave,
    % whose exist(name, 'class') accepts the option and does not implement it: 0 for every class. Wave 5, box job
    % cpc1-0084: meta.class.fromName answered nothing for every class too, the same 225 skips.) Under Octave every
    % generated classdef file IS offered: its cases make it through mojolearn.<Estimator> and fail there in Octave's
    % words when it does not load. Its parse error, if any, is read once by Octave's own parser (__parse_file__) and
    % is a FAILURE named with Octave's words (estimator_coverage; GaussianProcessRegressor's 14 member cases were
    % "class not found" with no reason given)
    file = fullfile(pkg, files(k).name);
    if strncmp(fileread(file), 'classdef', 8)
        offered{end + 1} = n; %#ok<AGROW>
        try
            feval('__parse_file__', file);  % (by name: MATLAB's parser takes no identifier with a leading _)
        catch err
            unloadable(end + 1, :) = {n, err.message}; %#ok<AGROW>
        end
    end
end
C.offered = sort(offered);
C.unloadable = unloadable;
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
    % (wave 17, matlab.log ExperimentalTwoLevelFeatureFreq x2: a position parameter's construct value (and a refusal's)
    % is given from 1, as the member cases' make gives it (mc_make); sources [0, 1] went 0-based and the core read
    % [-1, 0], "sources [-1, 0] outside 3 features")
    s = mojolearn.Model.schema_of(name);
    if isfield(s, 'param_names') && isfield(s, 'param_types')
        for q = 1:size(construct, 1)
            if mc_is_positions(construct{q, 1}, s.param_names, s.param_types)
                construct{q, 2} = mc_base1(construct{q, 2});
            end
        end
        if ~isempty(c.param) && mc_is_positions(c.param, s.param_names, s.param_types)
            c.value = mc_base1(c.value);
        end
    end
    c.construct = construct;
    c.fit_keywords = fit_kw;
    c.before_fit = '';
    if ~isempty(g(e, 'before_fit', '')), c.before_fit = g(e, 'before_fit_method', ''); end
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
               'U32', 'uint32', 'C64', 'single', 'C128', 'double', 'DATETIME_NS', 'int64', 'BOOL', 'logical', ...
               'F16', 'uint16');
% (lane r8-cpp-rust: BOOL as a logical array, the gateway's MOJOLEARN_DTYPE_BOOL form, as the member runner takes it;
% BF16 is the one word of the case format's table with no MATLAB class: the case is LEFT with that reason)
% (w12-audit, conformance_cases.py DTYPES "F16", the Go / Rust / Lean / C++ / Mojo runners' rule: the case's values
% encoded once to their IEEE half bits, `f16_bits`; base MATLAB has no half class, so the bits go as uint16, the
% gateway's MOJOLEARN_DTYPE_U16, the half bit storage widen_f16 takes beside F16)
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
elseif strcmp(dtype, 'BOOL')
    x = x ~= 0;
elseif strcmp(dtype, 'F16')
    x = f16_bits(x);
else
    x = cast(x, cls);
end
if prod(shape) ~= numel(x)
    why = sprintf('the array %s''s shape does not hold its data', g(m, 'key', ''));
    return;
end
if numel(shape) <= 1
    x = reshape(x, [], 1);
elseif numel(shape) == 2
    x = reshape(x, shape(2), shape(1)).';
else
    x = permute(reshape(x, fliplr(shape)), numel(shape):-1:1);
end
x = keep_complex(x, any(strcmp(dtype, {'C64', 'C128'})));
if strcmp(dtype, 'DATETIME_NS')
    % lane arrow-y: int64 nanoseconds since 1970 as the datetimes Model.m hands the gateway (array_value's form,
    % MOJOLEARN_DTYPE_DATETIME_NS, 8 bytes each)
    x = struct('ml_datetime_ns', x);
end
a = mojolearn.Model.shaped(x, shape);
end

function h = f16_bits(x)
% the IEEE binary16 bits of each double, rounded to nearest even from the double itself (no single step, so no double
% rounding); inf / nan / overflow and subnormals as IEEE says (Go's f16Bits, Rust's f16_bits). Test data only.
h = zeros(size(x), 'uint16');
for k = 1:numel(x)  % the case array's few elements
    b = typecast(double(x(k)), 'uint64');
    sgn = uint16(bitand(bitshift(b, -48), uint64(32768)));
    ex = double(bitand(bitshift(b, -52), uint64(2047)));
    man = bitand(b, uint64(4503599627370495));  % the 52 fraction bits
    if ex == 2047
        if man ~= 0
            h(k) = bitor(sgn, uint16(32256));  % nan
        else
            h(k) = bitor(sgn, uint16(31744));  % inf
        end
        continue;
    end
    e = ex - 1023 + 15;
    if e >= 31
        h(k) = bitor(sgn, uint16(31744));
    elseif e <= 0
        if e < -10
            h(k) = sgn;
        else
            % a subnormal half: the 53-bit significand in units of 2^-24 (a carry to 0x400 is the smallest normal)
            h(k) = bitor(sgn, uint16(f16_round(bitor(man, bitshift(uint64(1), 52)), 43 - e)));
        end
    else
        % a normal half: exponent and the top 10 fraction bits (a carry into the exponent is right, up to inf)
        h(k) = bitor(sgn, uint16(f16_round(bitor(bitshift(uint64(e), 52), man), 42)));
    end
end
end

function q = f16_round(m, shift)
% m >> shift rounded to nearest, ties to even (shift 1 .. 53)
q = bitshift(m, -shift);
low = bitand(m, bitshift(uint64(1), shift) - 1);
half = bitshift(uint64(1), shift - 1);
if low > half || (low == half && bitand(q, uint64(1)) == 1)
    q = q + 1;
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
column = mojolearn.Model.column();  % (the loaded library's column, once: the cases' column words)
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
    pnames = {};
    ptypes = {};
    if isfield(entry.spec, 'param_names'), pnames = entry.spec.param_names; end
    if isfield(entry.spec, 'param_types'), ptypes = entry.spec.param_types; end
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
                   'expect', {{}}, 'refusal', '', 'fail', '');
        if isempty(k.source), k.source = ''; end
        % (wave 2, as the C, Go, Rust, C++ and Lean runners' case_skip) a case of another column is not replayed: a fast
        % library's set_numeric_mode / set_numeric_profile case on an identical one answered 'identical' /
        % 'fp32_v1'; a column word this runner does not know FAILS the case, never skips it
        word = g(c, 'column', 'any');
        if isempty(word), word = 'any'; end
        here = mc_column(column, word);
        if isempty(here)
            k.fail = sprintf('a column word this runner does not know: %s', word);
        elseif ~here
            k.skip = sprintf('a case of column %s, not this library''s', word);
            dropped = dropped + 1;
            f.cases{end + 1} = k;
            continue;
        end
        vals = g(c, 'values', {});
        for q = 1:numel(vals)
            [v, why] = case_value(vals{q});
            if ~isempty(why)
                k.skip = ['MATLAB cannot pass ' why];
                break;
            end
            % lane thin9-g2 (mrun2-g2's doubt): a value of a position parameter is given from 1, as a MATLAB caller
            % gives it and as the member cases' `function` calls send it; the core takes it from 1 by the
            % "__index_base__" Model.m sends (core10). It was sent as given, 0-based, and read one lower
            if mc_is_positions(g(vals{q}, 'key', ''), pnames, ptypes)
                v = mc_base1(v);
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
            % core's "no position" is -1 in every base (decided item 4), not shifted. (wave 5: a nested item of a position
            % output, train.0 / members.1, is positions too: its output is the part before the first dot; default_folds
            % and butina_clustering expected them 0-based)
            if any(strcmp(entry.positions, strtok(name, '.')))
                values(values >= 0) = values(values >= 0) + 1;
            end
            text = g(e, 'text', []);
            shape = g(e, 'shape', []);
            if iscell(shape), shape = nums(shape); end
            k.expect{end + 1} = struct('name', name, 'values', values, 'tolerance', nums({g(e, 'tolerance', 0)}), ...
                                       'has_text', ischar(text), 'text', char(text), 'dtype', char(g(e, 'dtype', '')), ...
                                       'shape', shape, 'contains', char(g(e, 'contains', '')));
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
