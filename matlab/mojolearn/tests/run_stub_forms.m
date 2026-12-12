function rc = run_stub_forms()
%RUN_STUB_FORMS  The light forms test of the MATLAB adapter over the STUB core library (lane w18-stub, 2026-12-12).
%
%   rc = run_stub_forms()   0 when every check passed, else 1; one PASS / FAIL line per test and a count line.
%
%   The MEX built against src/capi/tests/stub/mojolearn_stub.c (tools/ops/adapter_forms.sh builds the stub into a
%   directory of its own and builds the MEX with build_mojolearn, MOJOLEARN_LIB_DIR naming that directory). No
%   estimator math, no fixture: what the adapter SENDS is checked in the stub's record of the call (stub.echo's TEXT
%   output: the MEX reaches no symbol outside the header), what it READS in the canned answers of the stub's functions.
%   Not part of run_tests (its run is unchanged):
%       octave --no-gui --eval "addpath('matlab/mojolearn/tests'); exit(run_stub_forms())"
%
%   What it cannot catch: anything the core computes or decides (that stays with the conformance cases).

here = fileparts(mfilename('fullpath'));
addpath(fileparts(here));
if exist('OCTAVE_VERSION', 'builtin') > 0
    warning('off', 'Octave:shadowed-function');
end
% always built from the current source against the stub (lane w20-forms: the second run used the first run's MEX,
% kept from before the mex fix, because a loadable gateway skipped the build; a few seconds)
build_mojolearn();
rehash;
tests = {@t_library, @t_arrays_sent, @t_values_sent, @t_dtypes_read, @t_ranks_read, @t_nested_read, ...
         @t_state_warnings_errors, @t_refused_set_params, @t_construction_with_a_block, @t_list_root_outputs};
failed = 0;
for k = 1:numel(tests)
    name = func2str(tests{k});
    try
        tests{k}();
        fprintf('PASS %s\n', name);
    catch err
        failed = failed + 1;
        fprintf('FAIL %s: %s\n', name, strrep(err.message, sprintf('\n'), ' '));
    end
end
fprintf('matlab stub forms: %d of %d tests failed\n', failed, numel(tests));
rc = double(failed > 0);
end

% ---- helpers

function spec = stub_spec()
% the spec of a stub function (the generated function files pass the manifest's; the stub's arrays are a and b)
spec = struct('positional', {{'a', 'b'}}, 'array_names', {{'a', 'b'}}, 'array_named', [false false], ...
              'array_lists', [false false], 'array_ranks', [13 13], 'output_names', {{}});
end

function out = stub_call(path, varargin)
[onames, outs] = mojolearn.Model.call_function_all(path, stub_spec(), varargin{:});
out = struct();
for k = 1:numel(onames)
    out.(onames{k}) = outs{k};
end
end

function rec = echo(varargin)
out = stub_call('stub.echo', varargin{:});
rec = out.call;
end

function l = rline(rec, head)
lines = strsplit(rec, sprintf('\n'));
for k = 1:numel(lines)
    if strncmp(lines{k}, [head ' '], numel(head) + 1)
        l = lines{k};
        return;
    end
end
error('stub_forms:fail', 'no line "%s" in the record: %s', head, rec);
end

function must(l, varargin)
for k = 1:numel(varargin)
    if isempty(strfind(l, varargin{k}))
        error('stub_forms:fail', '"%s" lacks "%s"', l, varargin{k});
    end
end
end

function check(cond, what)
if ~cond
    error('stub_forms:fail', '%s', what);
end
end

% ---- the tests

function t_library()
rec = echo();
check(strncmp(rec, 'function stub.echo', 18), rec);
end

function t_arrays_sent()
m = [1 2 3; 4 5 6];  % MATLAB's column-major matrix
must(rline(echo(m), 'array a'), 'dtype=F64', 'rank=2 shape=2x3', 'sum=21', 'row0=1,2,3');
must(rline(echo(single([1.5 2])), 'array a'), 'dtype=F32', 'sum=3.5');
must(rline(echo(int32([1 0 1])), 'array a'), 'sum=2');
must(rline(echo(uint8([1 0 1])), 'array a'), 'sum=2');
must(rline(echo(int8([1 0 1])), 'array a'), 'sum=2');
must(rline(echo(int16([1 0 1])), 'array a'), 'sum=2');
must(rline(echo(uint16([1 0 1])), 'array a'), 'sum=2');
must(rline(echo(uint64([1 0 1])), 'array a'), 'sum=2');
must(rline(echo(logical([1 0 1])), 'array a'), 'sum=2');
must(rline(echo(complex([1 0 1], [2 0 0])), 'array a'), 'sum=2');
must(rline(echo(reshape(0:7, 2, 2, 2)), 'array a'), 'rank=3 shape=2x2x2', 'sum=28');
must(rline(echo({'x', 'yy'}), 'array a'), 'dtype=TEXT', 'texts=x|yy');
end

function t_values_sent()
rec = echo('alpha', 0.5, 'n', int64(3), 'name', 'hi', 'flag', true, 'pair', [1 2]);
must(rline(rec, 'value alpha'), 'number=0.5');
must(rline(rec, 'value n'), 'integer=3');
must(rline(rec, 'value name'), 'kind=TEXT', 'text=hi');
must(rline(rec, 'value flag'), 'kind=BOOL');
must(rline(rec, 'value pair'), 'sum=3');
% (wave 23) a containers.Map is a mapping as a struct is: ONE TREE value (text keys and number keys alike)
rec = echo('cw', containers.Map({'a', 'b'}, {1, 2}), 'nk', containers.Map([0 1], {1.5, 3}), 'st', struct('a', 1));
must(rline(rec, 'value cw'), 'kind=TREE');
must(rline(rec, 'value nk'), 'kind=TREE');
must(rline(rec, 'value st'), 'kind=TREE');
end

function t_dtypes_read()
d = stub_call('stub.dtypes');
check(isequal(double(d.f32(:))', [1.5 -2]) && isa(d.f32, 'single'), 'f32');
check(isequal(double(d.f64(:))', [1.5 -2]), 'f64');
check(isequal(double(d.i32(:))', [7 -3]), 'i32');
check(isequal(double(d.u8(:))', [0 255]), 'u8');
check(isequal(double(d.i8(:))', [-128 127]), 'i8');
check(isequal(double(d.i16(:))', [-32768 32767]), 'i16');
check(isequal(double(d.u16(:))', [0 65535]), 'u16');
check(isequal(logical(d.bool(:))', [true false]), 'bool');
check(isequal(double(d.c128(:)).', [1+2i 3-4i]), 'c128');
check(isequal(cellstr(d.text(:))', {'a', 'bc', ''}) || isequal(d.text(:)', {'a', 'bc', ''}), 'text');
check(isempty(d.none), 'none');
end

function t_ranks_read()
r = stub_call('stub.ranks');
check(r.r0 == 1.5, 'r0');
check(isequal(double(r.r1(:))', [1 2 3]), 'r1');
check(isequal(double(r.r2), [1 2 3; 4 5 6]), 'r2');
check(isequal(size(r.r3), [2 2 2]) && r.r3(2, 2, 2) == 7 && r.r3(1, 1, 2) == 1, 'r3');
check(isempty(r.absent), 'absent');
check(isequal(size(r.zw), [2 0]), 'zw');
end

function t_nested_read()
n = stub_call('stub.nested');
check(iscell(n.a) && numel(n.a) == 2 && isequal(double(n.a{1}(:))', [1 2]) && strcmp(n.a{2}, 'x'), 'a');
check(isstruct(n.b) && n.b.k == 7 && n.b.m == 2.5, 'b');
s = stub_call('stub.sparse');
check(~isempty(s.m), 'm');
b = stub_call('stub.bytes');
check(iscell(b.items) && numel(b.items) == 2 && isequal(double(b.items{1}(:))', [97 0 98]) && isempty(b.items{2}), ...
      'items');
l = stub_call('stub.labels');
check(isequal(cellstr(l.fixed(:))', {'cat', 'dog'}) || isequal(l.fixed(:)', {'cat', 'dog'}), 'fixed');
end

function t_state_warnings_errors()
% the core's form of a function's NEW state (lane w22-tools): a scalar int64 handle word (the generated function adopts
% it by its handle_family), owned by the caller and freed once (command 'free', as Model.m's destructor)
s = stub_call('stub.state');
check(isscalar(s.model) && double(s.model) > 0, 'model');
mojolearn.internal.mojolearn_mex('free', s.model, 0);
% (wave 33, job 0101 forms "last warning " with no id: GNU Octave sets no lastwarn for a warning that is off, so the two
% stub warnings are left on (they print) and read back with lastwarn)
lastwarn('');
w = stub_call('stub.warn');
[msg, id] = lastwarn();
check(w.value == 1, 'warn value');
check(strcmp(id, 'mojolearn:RuntimeWarning') && ~isempty(strfind(msg, 'stub warning two')), ['last warning ' id]);
words = {'ValueError', 'TypeError', 'KeyError', 'IndexError', 'AttributeError', 'NotImplementedError', ...
         'RuntimeError', 'NotFittedError', 'MemoryError', 'UnsupportedModel'};
for k = 1:numel(words)
    raised = false;
    try
        stub_call('stub.refuse', 'kind', words{k});
    catch err
        raised = true;
        check(strcmp(err.identifier, ['mojolearn:' words{k}]), err.identifier);
        check(~isempty(strfind(err.message, ['stub refusal of kind ' words{k}])), err.message);
    end
    check(raised, words{k});
end
end

function t_refused_set_params()
m = mojolearn.KMeans('n_clusters', 3);
raised = false;
try
    m.set_params('n_clusters', 'refuse');
catch err
    raised = true;
    check(strcmp(err.identifier, 'mojolearn:ValueError'), err.identifier);
end
check(raised, 'set_params refuse');
p = m.get_params();
check(double(p.n_clusters) == 3, 'n_clusters after the refusal');
m.set_params('n_clusters', 5);
check(double(m.get_params('n_clusters')) == 5, 'n_clusters');
end

function t_construction_with_a_block()
% (wave 32, as python_capi/tests/test_stub_forms.py and go stub_forms_test.go) THE ONE-CALL CONSTRUCTION, the MEX's
% 'new_block' (mojolearn_estimator_new_with_block): named block arrays, X and the values in one call, a state the caller
% frees once; a held float32 array (returned as the core left it); a refused construction raises the
% core's ValueError. The MEX reaches no stub symbol (stub_last_call), so this checks what MATLAB sees.
w = single([1 2; 3 4]);
[h, fam, held] = mojolearn.internal.mojolearn_mex('new_block', 'StubBlock', {'alpha'}, {int64(4)}, {''}, ...
    {'weights', 'bias'}, {w, int64([5 6 7])}, [1 2 3], zeros(1, 0));
check(isscalar(h) && double(h) > 0 && isempty(held), 'new_block with a named block and X');
mojolearn.internal.mojolearn_mex('free', h, fam);
[h, fam, held] = mojolearn.internal.mojolearn_mex('new_block', 'StubBlock', {}, {}, {}, {'params'}, ...
    {single([1 2 3])}, [], 1);
check(double(h) > 0 && numel(held) == 1 && isequal(double(held{1}), [1 2 3]), 'new_block with a held float32 array');
mojolearn.internal.mojolearn_mex('free', h, fam);
raised = false;
try
    mojolearn.internal.mojolearn_mex('new_block', 'StubBlock', {'alpha'}, {'refuse'}, {''}, {'weights'}, {w}, [], ...
                                     zeros(1, 0));
catch err
    raised = true;
    check(strcmp(err.identifier, 'mojolearn:ValueError'), err.identifier);
end
check(raised, 'a refused construction with a block');
end

function t_list_root_outputs()
% (wave 33) a RESULT that is THE LIST FORM's root (every field path starts at an item segment) for a method whose
% manifest names several outputs (Generator.dropout's y, key; a split's pairs): one output asked is the whole list;
% several asked spread the list, item k as output k ([y, key] = ...), the outputs past the list's end empty.
mi = struct('outputs', {{'y', 'key'}});
meta = struct('ml_form', [1 1], 'nesting', {{''}}, 'nesting_forms', 2, 'nesting_counts', 2);
out = mojolearn.Model.result_value({'0', '1'}, {[1 2], int64(9)}, mi, 1, meta);
check(numel(out) == 1 && iscell(out{1}) && numel(out{1}) == 2 && isequal(out{1}{1}, [1 2]), 'one output: the list');
out = mojolearn.Model.result_value({'0', '1'}, {[1 2], int64(9)}, mi, 3, meta);
check(numel(out) == 3 && isequal(out{1}, [1 2]) && out{2} == 9 && isempty(out{3}), 'three outputs: the items spread');
% a list of pairs: [p1, p2] = ... gives each (train, test) pair whole
meta = struct('ml_form', [1 1], 'nesting', {{'', '0', '1'}}, 'nesting_forms', [1 2 2], 'nesting_counts', [2 2 2]);
out = mojolearn.Model.result_value({'0.0', '0.1', '1.0', '1.1'}, {1, 2, 3, 4}, mi, 2, meta);
check(isequal(out{1}, {1, 2}) && isequal(out{2}, {3, 4}), 'two outputs of a list of pairs: each pair');
% a root the core sent without its "@nesting" (a mapping of items "0", "1") spreads in the core's order
out = mojolearn.Model.result_value({'0', '1'}, {5, 6}, mi, 2, struct('ml_form', [1 0]));
check(out{1} == 5 && out{2} == 6, 'two outputs of an unnested item root');
end
