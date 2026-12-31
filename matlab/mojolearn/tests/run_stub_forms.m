function rc = run_stub_forms()
%RUN_STUB_FORMS  The light forms test of the MATLAB adapter over the STUB core library (lane w18-stub, 2026-12-12).
%
%   rc = run_stub_forms()   0 when every check passed, else 1; one PASS / FAIL line per test and a count line.
%
%   The MEX built against src/capi/tests/stand_in/, the Mojo stand-in (tools/ops/adapter_forms.sh builds the stub into a
%   directory of its own and builds the MEX with build_mojolearn, MOJOLEARN_LIB_DIR naming that directory). No
%   estimator math, no fixture: what the adapter SENDS is checked in the stub's record of the call (stub.echo's TEXT
%   output: the MEX reaches no symbol outside the header), what it READS in the canned answers of the stub's functions.
%   The MATLAB adapter's one test (tools/ops/adapter_forms.sh runs it):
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
         @t_state_warnings_errors, @t_refused_set_params, @t_construction_with_a_block, @t_list_root_outputs, ...
         @t_sizing_call_dtypes, @t_keywords, @t_fit_y_vector_against_matrix, @t_model_bytes_and_path, @t_handles, ...
         @t_matlab_own_names, @t_notice_words, @t_internal_helpers, @t_wrong_abi_and_schema, @t_nested_value_whole, ...
         @t_table_x, @t_error_fields_and_mat_file, @t_verify_call_and_rows, @t_method_output_marked_absent, ...
         @t_keyed_states, @t_matrix_values_and_ids, @t_given_positions_as_matlab_holds_them, @t_genes_as_matlab_counts_them, ...
         @t_sparse_x_transform_and_fit_transform, @t_written_arrays_are_copies, @t_frozen_distribution, ...
         @t_interpolator_objects, @t_interpolator_object_changed, @t_object_as_its_array, ...
         @t_nonlinear_constraint, @t_path_object};
% the generated typed entries (run_stub_forms_typed.m, tools/ops/gen_adapters.py --lang matlab)
% (a missing generated file is a failure, never a silent pass: run tools/ops/gen_adapters.py --lang matlab)
if exist('run_stub_forms_typed', 'file') ~= 2
    error('stub_forms:fail', 'run_stub_forms_typed.m is missing: run python3 tools/ops/gen_adapters.py --lang matlab');
end
tests = [tests, run_stub_forms_typed()];
global ML_FORMS_OMITTED
ML_FORMS_OMITTED = {};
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
for k = 1:numel(ML_FORMS_OMITTED)
    fprintf('OMITTED %s\n', ML_FORMS_OMITTED{k});
end
fprintf('matlab stub forms: %d of %d tests failed, %d omitted\n', failed, numel(tests), numel(ML_FORMS_OMITTED));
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
% a library name of any length and form is held whole and handed to the selector unchecked (no pattern, no 128-byte
% cap of the gateway's own); once a library is loaded the session's one-library rule answers, naming the whole name
long = ['mojolearn_core_' repmat('x', 1, 300)];
try
    mojolearn.internal.mojolearn_mex('use', long);
    check(false, 'a second library name was taken after the load');
catch err
    check(~isempty(strfind(err.message, long)), err.message);
    check(isempty(strfind(err.message, 'is not a core library name')), err.message);
end
global ML_FORMS_OMITTED
ML_FORMS_OMITTED{end + 1} = ['t_library: an explicit library name refused by the selector needs a session that has ' ...
                             'not loaded a library yet (this test loads the stub once)'];
% lane w687 (L4): MATLAB's device path is a refusal in words naming gather() (mojolearn_mex.c ml_gpu_words); a gpuArray
% needs the Parallel Computing Toolbox and a GPU, which GNU Octave and this stub run have not
ML_FORMS_OMITTED{end + 1} = 't_library: a gpuArray refused naming gather(x) needs the Parallel Computing Toolbox and a GPU';
% lane w691 (ABI 17): no CPU DLPack tensor in: MATLAB has no DLPack owner (its device path is the refusal above), so
% the core's lend (mojolearn_dlpack_lend) is not exposed here and its forms case is the other languages'
ML_FORMS_OMITTED{end + 1} = ['t_library: a CPU DLPack tensor (the core''s lend) needs a DLPack owner, which MATLAB ' ...
                             'has none of (its device path is refused naming gather(x))'];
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
must(rline(echo({'x', 'yy'}), 'array a'), 'dtype=TEXT', 'bytes=5', 'texts=x|yy');
% a text holding a NUL is the core's to refuse (lane w712): sent with the byte count that shows it
must(rline(echo({'a', ['b' char(0) 'c']}), 'array a'), 'shape=2 bytes=6');
end

function t_values_sent()
rec = echo('alpha', 0.5, 'n', int64(3), 'name', 'hi', 'flag', true, 'pair', [1 2]);
must(rline(rec, 'value alpha'), 'number=0.5');
must(rline(rec, 'value n'), 'integer=3');
must(rline(rec, 'value name'), 'kind=TEXT', 'text=hi');
must(rline(rec, 'value flag'), 'kind=BOOL');
must(rline(rec, 'value pair'), 'sum=3');
% lane w712: a list of models' names described with their byte count, so one may hold the unit separator
rec = echo('steps', {{['a' char(31) 'b'], mojolearn.KMeans()}, {'c', mojolearn.KMeans()}});
must(rline(rec, 'value steps'), 'kind=ESTIMATOR_LIST', 'count=2 bytes=6');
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
check(islogical(d.bool) && isequal(d.bool(:)', [true false]), 'bool');  % (lane w712: the core's bytes as they are)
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
% lane w791: a sparse answer goes back in as it is (splu's L and U to splu_solve), and so does a MATLAB sparse matrix
rec = echo('a', s.m);
check(~isempty(strfind(rline(rec, 'array a'), 'layout=sparse format=csc rows=2 cols=3 nnz=3')), rec);
rec = echo('a', sparse([1 1 2], [1 3 2], [1 2 3], 2, 3));
check(~isempty(strfind(rline(rec, 'array a'), 'layout=sparse format=csc rows=2 cols=3 nnz=3')), rec);
b = stub_call('stub.bytes');
check(iscell(b.items) && numel(b.items) == 2 && isequal(double(b.items{1}(:))', [97 0 98]) && isempty(b.items{2}), ...
      'items');
l = stub_call('stub.labels');
check(isequal(cellstr(l.fixed(:))', {'cat', 'dog'}) || isequal(l.fixed(:)', {'cat', 'dog'}), 'fixed');
% THE KEY SEGMENTS, decoded by the core through the gateway's 'keys' (every form of the grammar), and a shared table's
% key type chosen from every key: a text key "7" beside an int key was read as the number 7 (refused now, in words)
[t, k] = mojolearn.internal.mojolearn_mex('keys', {'a%2Eb', '%s7', '%i-1', '%r0%2E5', '%T', '%F', '%N', '3', 'x%25y'});
check(isequal(t, {'a.b', '7', '-1', '0.5', 'True', 'False', 'None', '3', 'x%y'}), 'key texts');
check(ischar(k{2}) && isa(k{3}, 'int64') && k{3} == -1 && k{4} == 0.5 && islogical(k{5}) && k{5} && ~k{6} && ...
      isempty(k{7}) && isa(k{8}, 'int64') && k{8} == 3, 'key values');
check(isequal(mojolearn.Model.path_parts('d.%T.%s7.a%2Eb'), {'d', 'true', '7', 'a.b'}), 'path_parts');
% a path or a shared table is decoded by the core once per session, then read from memory (+internal/ml_keys.m; as
% Python's _segment and R's .ml_segments): the second read of the same path gives the same parts with no gateway call,
% and a forgotten memory decodes again to the same parts
mojolearn.internal.ml_keys();
[t1, k1, d1] = mojolearn.internal.ml_keys('d.%T.%s7.a%2Eb');
[t2, k2, d2] = mojolearn.internal.ml_keys('d.%T.%s7.a%2Eb');
check(isequal(t1, {'d', 'True', '7', 'a.b'}) && isequal(t1, t2) && isequal(k1, k2), 'a path read twice: the same keys');
check(d1 && ~d2, 'a path read twice: the gateway asked once');
[t3, ~, d3] = mojolearn.internal.ml_keys('3.%i-1', {'3', '%i-1'});
[~, ~, d4] = mojolearn.internal.ml_keys('3.%i-1', {'3', '%i-1'});
check(isequal(t3, {'3', '-1'}) && d3 && ~d4, 'a shared table by its joined key, the gateway asked once');
mojolearn.internal.ml_keys();
check(isequal(mojolearn.Model.path_parts('d.%T.%s7.a%2Eb'), {'d', 'true', '7', 'a.b'}), 'path_parts after forget');
m = mojolearn.Model.read_result({'3', '%i-1'}, {1.5}, struct('ml_form', [6 0]));
check(strcmp(m.KeyType, 'int64') && isKey(m, int64(-1)) && m(int64(3)) == 1.5, 'an int key table');
m = mojolearn.Model.read_result({'%s7', 'a%2Eb'}, {1.5}, struct('ml_form', [6 0]));
check(strcmp(m.KeyType, 'char') && isKey(m, '7') && isKey(m, 'a.b'), 'a text key table');
refused = false;
try
    mojolearn.Model.read_result({'3', '%s7'}, {1.5}, struct('ml_form', [6 0]));
catch err
    refused = strcmp(err.identifier, 'mojolearn:keys');
end
check(refused, 'a table of number and text keys is refused in words');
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
        if isa(err, 'mojolearn.Error') && strcmp(words{k}, 'NotFittedError')  % (never under Octave: Error.m)
            check(strcmp(err.Code, 'NOT_FITTED'), err.Code);
        end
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
% a MATLAB double (3 and 5 above) is handed over as it is, FLOAT | UNTYPED, and the core applies the int-or-float
% rule by the parameter's type (the stand-in keeps a value as given, so its answer for those is the double; agent task
% w281: the int32 check below was made on them)
must(rline(echo('f', 3), 'value f'), 'kind=FLOAT', 'flags=1024', 'number=3 ');
% an int answer has the type its schema range states, whatever its value (core/schema/int_ranges/int_ranges.json):
% n_clusters is 32-bit by definition, an int32; any other integer the int64 the core stores (was a double within 2^53).
% Checked on an INT answer: a value given as a MATLAB integer is handed over as INT and answered as one
q = mojolearn.KMeans('n_clusters', int64(3));
qp = q.get_params();
check(isa(qp.n_clusters, 'int32') && double(qp.n_clusters) == 3, class(qp.n_clusters));
q.set_params('n_clusters', int64(6));
qn = q.get_params('n_clusters');
check(isa(qn, 'int32') && double(qn) == 6, class(qn));
check(isa(mojolearn.Model.int_answer(int64(2)^40, 'random_state'), 'int64'), 'a 64-bit parameter stays int64');
threw = false;
try
    mojolearn.Model.int_answer(int64(2)^40, 'n_iter_');
catch
    threw = true;
end
check(threw, 'a 32-bit name outside int32 is refused, never saturated');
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

function t_sizing_call_dtypes()
% the sizing call (mojolearn_function_call_form) is given the block the call takes, its addresses included (lane w691,
% ABI 17), so each array's real ELEMENT dtype reaches it: the core reads it from the descriptor (every numeric MATLAB
% array is described: its bare MOJOLEARN_LAYOUT_STRIDED word was read as float32)
echo(logical([1 0 1; 0 1 1]));
must(rline(stub_call('stub.form').call, 'array a'), 'dtype=BOOL', 'rank=2 shape=2x3');
echo([1 2 3 4]);
must(rline(stub_call('stub.form').call, 'array a'), 'dtype=F64');
echo(int32([1 2]));
must(rline(stub_call('stub.form').call, 'array a'), 'dtype=I32');
end

function t_keywords()
% absent against empty, int64(2) against 2, NaN bits, a map of numeric keys and one of number values
rec = echo(zeros(1, 0));
check(isempty(strfind(rline(rec, 'array a'), 'none')), 'an empty array was sent as none');
check(isempty(strfind(rec, 'array b')), 'an absent array was sent');
rec = echo('items', zeros(1, 0), 'i', int64(2), 'f', 2);
check(isempty(strfind(rline(rec, 'value items'), 'kind=NONE')), 'an empty list was sent as None');
must(rline(rec, 'value i'), 'kind=INT', 'integer=2');
must(rline(rec, 'value f'), 'kind=FLOAT', 'number=2 ');
% the header's one form of an integer outside int64: UNTYPED | INT with its decimal spelling, a BIGINT node inside a
% nested value; the gateway computes, saturates or refuses nothing (was a TEXT value, and saturated inside a tree)
rec = echo('big', intmax('uint64'), 'nested', {intmax('uint64')});
must(rline(rec, 'value big'), 'kind=INT', 'flags=1024', 'text=18446744073709551615');
must(rline(rec, 'value nested'), 'B18446744073709551615');
payload = typecast(bitor(bitshift(uint64(hex2dec('7FF80000')), 32), uint64(1)), 'double');  % 0x7FF8000000000001
rec = echo('nan', NaN, 'payload', payload, 'zero', -0);
check(~isempty(strfind(rline(rec, 'value nan'), 'bits=7ff8000000000000')) || ...
      ~isempty(strfind(rline(rec, 'value nan'), 'bits=fff8000000000000')), rline(rec, 'value nan'));
must(rline(rec, 'value payload'), 'bits=7ff8000000000001');
must(rline(rec, 'value zero'), 'bits=8000000000000000');
rec = echo('numeric', containers.Map([1 2], {0.5, 1.5}), 'numbers', containers.Map({'a', 'b'}, {1, 2}));
must(rline(rec, 'value numeric'), 'map=n:1=n:0.5;n:2=n:1.5;');
l = rline(rec, 'value numbers');
must(l, 'map=t:a=n:1;t:b=n:2;');
at = strfind(l, 'map=');
% search past 'map=' itself: its '=' before the first key's 't:' is not a text value
check(isempty(strfind(l(at(1) + 4:end), '=t:')), 'number values were sent as texts');
end

function t_fit_y_vector_against_matrix()
% (MATLAB has no rank-1 array: a y is n x 1 as MATLAB holds it, and a row or column vector is the vector form; the
% record shows what the adapter states)
m = mojolearn.LinearRegression();
m = m.fit(ones(3, 2), [1; 2; 3]);
l = rline(stub_call('stub.last').call, 'array y');
check(~isempty(strfind(l, 'rank=1 shape=3')) || ~isempty(strfind(l, 'rank=2 shape=3x1')), l);
% the text labels of several outputs: a cell matrix, its values column by column with its two extents
m = mojolearn.KNeighborsClassifier();
m = m.fit(ones(3, 2), {'a', 'x'; 'b', 'yy'; 'a', 'x'});
must(rline(stub_call('stub.last').call, 'array y'), 'dtype=TEXT', 'layout=F', 'rank=2 shape=3x2', 'texts=a|b|a|x|yy|x');
% a function's array (cross_val_predict's y, train_test_split's stratify) in the same form
must(rline(echo({'a', 'x'; 'b', 'yy'; 'a', 'x'}), 'array a'), 'rank=2 shape=3x2', 'texts=a|b|a|x|yy|x');
end

function t_method_output_marked_absent()
% the stub's kneighbors leaves the distances out under return_distance=false and marks them 0 in "@present": the
% first output is then the indices, as the API MATLAB mirrors answers them alone
m = mojolearn.NearestNeighbors('n_neighbors', 2);
m = m.fit(ones(3, 1));
[d, i] = m.kneighbors(ones(2, 1));
check(isa(d, 'single') && isequal(double(d), [0.5 1.5; 2.5 3.5]), 'distances');
check(isequal(double(i), [0 1; 2 3]), 'indices');
only = m.kneighbors(ones(2, 1), 'return_distance', false);
must(stub_call('stub.last').call, 'value return_distance');
check(isequal(size(only), [2 2]) && isequal(double(only), [0 1; 2 3]), 'indices alone');
end

function t_matrix_values_and_ids()
% (lane w712a: the stand-in reads an array value back as 1 .. 6 in two rows, date-times as the ticks 1 .. 4 in two rows,
% in the order the call's flags ask; nothing is reordered in MATLAB)
m = mojolearn.KMeans('init', [0.5 1.5 2.5; 3.5 4.5 5.5]);
check(isequal(m.get_params('init'), [1 2 3; 4 5 6]), 'an array value read back');
if exist('datetime', 'class') || exist('datetime', 'file')
    p = mojolearn.ProphetForecaster('changepoints', [datetime(2020, 1, 1); datetime(2021, 1, 1)]);
    v = p.get_params('changepoints');
    check(isequal(size(v), [2 2]) && v(1, 2) < v(2, 1), 'date-times read back');
end
% a matrix of ids: described as MATLAB holds it, its first row 1, 2 (the core reads the rows in order)
t = mojolearn.BpeTokenizer();
t.decode_bytes([1 2; 3 4]);
must(rline(stub_call('stub.last').call, 'array X'), 'rank=2 shape=2x2', 'row0=1,2');
end

function t_keyed_states()
% (lane w712a: the canned group "attribute:fitters_": two new states, "@keys" int64 2 and 5) a containers.Map by the
% numbers the core states, never by their texts
m = mojolearn.CauseSpecificCoxFitter();
m = m.fit(ones(3, 1), [1; 2; 3], 'event_observed', [2; 5; 0]);
fitters = m.fitters_;
check(isa(fitters, 'containers.Map') && isequal(sort(cell2mat(fitters.keys())), [2 5]), 'the keys');
one = fitters(5);
check(isa(one, 'mojolearn.Model') && strcmp(one.Estimator, 'CoxPHFitter'), 'the model');
end

function t_given_positions_as_matlab_holds_them()
% (2026-12-16) OrderedRMSE fit's permutation is marked "positions": the core takes the state's base 1 once
% (src/core/index_base.mojo), so the gateway shifts nothing: the stub's record shows the 1-based values sent
m = mojolearn.OrderedRMSE();
m = m.fit(reshape(1:10, 5, 2), (1:5)', 'permutation', [3 1 5 2 4]);
must(rline(stub_call('stub.last').call, 'value permutation'), 'sum=15');  % 3 + 1 + 5 + 2 + 4, not 10
end

function t_genes_as_matlab_counts_them()
% (2026-12-16) spatial_autocorr's genes are marked "positions" in and out: MATLAB sends them as it holds them with
% "__index_base__" 1 and the core takes the 1 once (the refusals of 0, p + 1 and a negative are the core's:
% tests/native/spatial_autocorr_genes_base_check.mojo); first and last column of a 4 x 3 X
X = single(reshape(1:12, 4, 3));
conn = single([0 1 0 0; 1 0 1 0; 0 1 0 1; 0 0 1 0]);
mojolearn.spatial_autocorr(X, conn, 'genes', int32([1 3]));
rec = stub_call('stub.last').call;
must(rline(rec, 'array genes'), 'rank=1 shape=2', 'sum=4');  % 1 + 3, not 0 + 2
must(rline(rec, 'value __index_base__'), 'integer=1');
end

function t_model_bytes_and_path()
m = mojolearn.KMeans('n_clusters', 2);
bytes = m.save_model();
a = mojolearn.Model.load_model(uint8(bytes), 'KMeans');
rec_bytes = stub_call('stub.last').call;
path = [tempname() '.bin'];
m.save_model(path);
b = mojolearn.Model.load_model(path, 'KMeans');
rec_path = stub_call('stub.last').call;
delete(path);
check(strncmp(rec_bytes, 'load ', 5) && ~isempty(strfind(rec_bytes, 'class=KMeans')), rec_bytes);
check(strcmp(rec_bytes, rec_path), [rec_bytes ' / ' rec_path]);
clear a b m
end

function t_handles()
% a function's new state above 2^53 is answered as its exact int64 word (the mex's scalar rule), freed once by it; a
% freed or unknown handle refused
c = stub_call('stub.counts');
live = double(c.live);
doubles = double(c.double_frees);
s = stub_call('stub.big_state');
check(isa(s.model, 'int64') && s.model > int64(2)^53, class(s.model));
check(strcmp(mojolearn.internal.mojolearn_mex('class', s.model), 'KMeans'), 'the class read through the exact word');
c = stub_call('stub.counts');
check(double(c.live) == live + 1, 'the new state is live');
mojolearn.internal.mojolearn_mex('free', s.model, 0);
c = stub_call('stub.counts');
check(double(c.live) == live && double(c.double_frees) == doubles, 'not freed exactly once (the exact word)');
k = mojolearn.KMeans();
p = k.get_params();  %#ok<NASGU>
clear k
c = stub_call('stub.counts');
check(double(c.live) == live && double(c.double_frees) == doubles, 'a model was not freed exactly once');
raised = false;
try
    mojolearn.internal.mojolearn_mex('class', int64(12345));
catch
    raised = true;
end
check(raised, 'a handle this library never made was taken');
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

% ---- the adapter's own checks, moved from the deleted run_tests.m (no core computation: names, the gateway's
% handshake refusals, the warning identifiers, the internal data, the table X's layout, a nested value passed whole, a
% MAT-file model refused)

function err = expect_refusal(f, part)
err = [];
try
    f();
catch e
    err = e;
end
check(~isempty(err), ['no refusal (want "' part '")']);
check(isempty(part) || ~isempty(strfind(err.message, part)), ['"' err.message '" lacks "' part '"']);
end

function t_matlab_own_names()
% the generator suffixes a core name that is one of MATLAB's own (matlab_own_names.txt); its handle section is checked
% against the live list: a handle method the file lacks fails, naming itself (add it to the file and regenerate)
here = fileparts(mfilename('fullpath'));
file = fullfile(fileparts(fileparts(fileparts(here))), 'tools', 'ops', 'adapter_templates', 'matlab_own_names.txt');
% (the forms test runs from the checkout, tools/ops/adapter_forms.sh: a missing list is a failure)
check(exist(file, 'file') == 2, ['no checkout beside the package: ' file]);
lines = regexp(fileread(file), '\r?\n', 'split');
listed = {};
for k = 1:numel(lines)  % (the file's few lines)
    line = strtrim(regexprep(lines{k}, '#.*$', ''));
    if ~isempty(line)
        listed{end + 1} = line; %#ok<AGROW>
    end
end
own = methods('handle');  % (unanswered here: the case fails with the interpreter's words)
own = own(~strcmp(own, 'handle'));
missing = own(~ismember(own, listed));
check(isempty(missing), ['handle methods missing from ' file ': ' strjoin(missing(:)', ', ')]);
end

function t_notice_words()
% each notice category (MOJOLEARN_NOTICE_CATEGORY_* 1 .. 9) is raised with its Python warning class as the identifier
words = {'UserWarning', 'RuntimeWarning', 'UndefinedMetricWarning', 'DataConversionWarning', 'DeprecationWarning', ...
         'ComplexWarning', 'NumericProfileSpeedWarning', 'FitFailedWarning', 'OptimizeWarning'};
for k = 1:numel(words)
    id = ['mojolearn:' words{k}];
    warning('error', id);
    got = '';
    try
        feval('mojolearn.internal.ml_warn', {sprintf('notice %d', k)}, k);
    catch err
        got = err.identifier;
    end
    warning('off', id);
    check(strcmp(got, id), sprintf('category %d is %s (got %s)', k, id, got));
end
end

function t_internal_helpers()
% the generated data and the MEX are in +mojolearn/+internal, called by their full names
c = mojolearn.internal.ml_generated();
check(isfield(c, 'schema_hash') && ~isempty(c.schema_hash), 'mojolearn.internal.ml_generated() gave no schema_hash');
mojolearn.internal.mojolearn_mex('loaded');
s = feval('mojolearn.internal.ml_schema_data', 'KMeans');
check(strcmp(s.name, 'KMeans'), ['feval of mojolearn.internal.ml_schema_data gave ' s.name]);
check(isempty(mojolearn.internal.ml_schema_data('NoSuchEstimator')), 'an unknown name has a schema');
end

function t_wrong_abi_and_schema()
% the gateway's handshake: a header version or a schema hash other than the generated one is refused in words
c = mojolearn.internal.ml_generated();
expect_refusal(@() mojolearn.Model.gateway('check_abi', c.abi_version - 1), ...
               sprintf('C API version %d', c.abi_version - 1));
mojolearn.Model.gateway('check_abi', c.abi_version);
expect_refusal(@() mojolearn.Model.gateway('load', '1'), 'generated from estimator schema 1');
end

function t_nested_value_whole()
% a cell of tuples is ONE nested value the gateway packs as a TREE: rich_value hands it on as it is
t = mojolearn.Model.rich_value({{'w', 1}, {'b', 2}});
check(isequal(t, {{'w', 1}, {'b', 2}}), 'a cell of tuples is passed on whole (one TREE value)');
end

function t_table_x()
% THE TABLE X as the gateway lays it out, read back without a core call ('table_describe'); MATLAB's (Octave has no
% table or categorical)
if ~(exist('table', 'class') || exist('table', 'file')) || ~(exist('categorical', 'class') || exist('categorical', 'file'))
    global ML_FORMS_OMITTED
    ML_FORMS_OMITTED{end + 1} = 't_table_x: this interpreter has no table or categorical (GNU Octave): the table X is MATLAB''s';
    return;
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
check(isequal(c.tags, uint8([3; 0; 2])), 'tags TEXT, NONE, REAL');
check(isequal(c.offsets, int64([0; 3; 3; 3])) && isequal(char(c.text), 'red'), 'offsets and the UTF-8 text');
check(typecast(c.words(3), 'double') == 5, 'a real cell''s float64 bits in its word');
k = p{3};
check(k.kind == CODES && k.feature == 2 && k.flags == 1 && k.count == 1 && k.dtype == 9 && k.extent == 3, ...
      'a categorical: one CODES piece, uint32 codes, MOJOLEARN_COLUMN_ONE_BASED, one category piece');
check(isequal(t.vars{3}, uint32([2; 0; 1])), 'MATLAB''s codes from 1, 0 for <undefined>');
check(k.categories.kind == CELLS && k.categories.rows == 2 && isequal(k.categories.tags, uint8([3; 3])) && ...
      isequal(char(k.categories.text), 'ab') && isequal(k.categories.offsets, int64([0; 1; 2])), ...
      'its categories in code order as text cells');
check(p{4}.kind == NUMBERS && p{4}.feature == 3 && p{4}.dtype == 2 && p{5}.feature == 4 && p{5}.dtype == 2, ...
      'an int32 variable of two columns: two I32 pieces');
check(p{6}.kind == NUMBERS && p{6}.feature == 5 && p{6}.dtype == 16, 'a logical column: BOOL numbers');
n = p{7};
check(n.kind == CELLS && n.feature == 6 && isequal(n.tags, uint8([3; 0; 3])) && isequal(char(n.text), 'uw'), ...
      'a string column: text cells, <missing> NONE');
expect_refusal(@() mojolearn.internal.mojolearn_mex('table_describe', struct('mojolearn_table', true)), 'table');
end

function t_error_fields_and_mat_file()
% MATLAB only (Octave has no MException class to extend and saves no classdef object): a refusal's fields are a
% mojolearn.Error's Fields; a model loaded from a MAT file has no state (Model.m's Handle is Transient) and is refused
% by the core in its words for a closed model, "RuntimeError: this <Class> has been closed" (SCHEMA_CLOSED_TEXT,
% matlab/README.md "Lifetime"), as every adapter's forms test asks; the adapter passes the handle 0 and adds no words
% (lane w498: the test still asked for the adapter's old own words "has no native state", deleted when the refusal
% moved into the core; GNU Octave omits this test, so the first run on real MATLAB was the first to read it)
if exist('OCTAVE_VERSION', 'builtin') > 0
    global ML_FORMS_OMITTED
    ML_FORMS_OMITTED{end + 1} = ['t_error_fields_and_mat_file: GNU Octave has no MException class to extend and ' ...
                                 'saves no classdef object: mojolearn.Error and MAT-file models are MATLAB''s'];
    return;
end
e = mojolearn.Error('mojolearn:UnsupportedModel', 'UnsupportedModel: no reader', struct('source', '/m/a.onnx'));
check(isa(e, 'MException') && strcmp(e.Fields.source, '/m/a.onnx'), 'mojolearn.Error does not carry its fields');
m = mojolearn.Model.make('KMeans', {'n_clusters', 2});
m.fit([1 2; 3 4; 5 6]);
file = [tempname() '.mat'];
cleanup = onCleanup(@() delete(file));
save(file, 'm');
loaded = load(file);
check(loaded.m.Handle == 0, 'a loaded model has a state handle');
err = expect_refusal(@() loaded.m.predict([1 2]), 'this KMeans has been closed');
check(strcmp(err.identifier, 'mojolearn:RuntimeError'), ['a closed model''s refusal is ' err.identifier]);
end

function t_verify_call_and_rows()
% THE VERIFY'S FORMS: the MEX's 'verify' (+mojolearn/verify.m's one call) sends every lane and the tamper flag as given
% and reads every row of the report and of the coverage (the stub's canned two-lane report)
for flags = [0 1]
    [names, values] = mojolearn.internal.mojolearn_mex('verify', false, int64(flags), int64(-1));
    rec = stub_call('stub.last').call;
    check(strncmp(rec, sprintf('verify_run lane=-1 flags=%d', flags), numel(sprintf('verify_run lane=-1 flags=%d', flags))), rec);
    lane = values{strcmp(names, 'lane')};
    outcome = values{strcmp(names, 'outcome')};
    check(numel(lane) == 2 && any(strcmp(cellstr(lane), 'stub.function')), 'the lanes read');
    check(isequal(double(outcome(:))', [0 flags]), 'the outcomes read');
end
% the optional verify test (the manifest's verify_test): its name to mojolearn_verify_find as given, its lane to
% mojolearn_verify_run; an unknown name refused by the core
% (the two calls the generated verify.m makes; verify.m's table is MATLAB's, not GNU Octave's)
lane = mojolearn.Model.verify_lane('stub.function');
check(lane == 1 && strncmp(stub_call('stub.last').call, 'verify_find stub.function', 25), 'the named test''s lane');
[names, values] = mojolearn.internal.mojolearn_mex('verify', false, int64(0), int64(lane));
rec = stub_call('stub.last').call;
check(strncmp(rec, 'verify_run lane=1 flags=0', 25), rec);
check(numel(values{strcmp(names, 'lane')}) == 2, 'a named test answers the report');
try
    mojolearn.Model.verify_lane('no_such_test');
    check(false, 'an unknown verify test was not refused');
catch err
    check(~isempty(strfind(err.message, 'no verify test named')), err.message);
end
[names, values] = mojolearn.internal.mojolearn_mex('verify', true, int64(0), int64(-1));
check(strncmp(stub_call('stub.last').call, 'verify_coverage', 15), 'the coverage call');
check(numel(values{strcmp(names, 'name')}) == 1, 'the coverage row read');
end

function t_frozen_distribution()
% lane w705b: a frozen distribution's method makes exactly the call of its function form with the held arguments (the
% same record, stub.last, which keeps a schema function's call too), so the same answer, bit for bit: a method of an own
% array, of none, of an optional array and of values
x = [0; 1; 2];
d = mojolearn.stats.norm.frozen(1, 2);
pairs = {'cdf', @() mojolearn.stats.norm.cdf(x, 1, 2), @() d.cdf(x); ...
         'mean', @() mojolearn.stats.norm.mean(1, 2), @() d.mean(); ...
         'interval', @() mojolearn.stats.norm.interval(0.9, 1, 2), @() d.interval(0.9); ...
         'expect', @() mojolearn.stats.norm.expect(1, 2, 'lb', 0), @() d.expect('lb', 0); ...
         'rvs', @() mojolearn.stats.norm.rvs(1, 2, 'size', int64(3), 'random_state', int64(7)), ...
         @() d.rvs('size', int64(3), 'random_state', int64(7))};
for k = 1:size(pairs, 1)
    pairs{k, 2}();
    want = stub_call('stub.last').call;
    pairs{k, 3}();
    head = sprintf('function stats.norm.%s\n', pairs{k, 1});
    check(strncmp(want, head, numel(head)) && strcmp(stub_call('stub.last').call, want), pairs{k, 1});
end
end

function t_interpolator_objects()
% lane w779: an interpolator object makes its functions' calls with the data it holds; an argument of the call that is
% also held stands for the held one when it is given, [] leaves it
ip_x = [0; 1; 3];
ip_y = [0; 10; 30];
at = [0.5; 2];
s = mojolearn.interpolate.interp1d(ip_x, ip_y, 'kind', 'nearest', 'assume_sorted', true);
axes_ = {[0; 1], [0; 1]};
v = [1 2; 3 4];
g = mojolearn.interpolate.RegularGridInterpolator(axes_, v, 'method', 'nearest');
% (the body of interp1d's one method has no function of its own: called by its path)
line = mojolearn.internal.ml_function_spec('interpolate.interp1d_values');
check(isempty(which('mojolearn.interpolate.interp1d_values')), 'a method''s body is no function of the package');
pairs = {'interp1d_values', @() mojolearn.Model.call_function_all('interpolate.interp1d_values', line.spec, ip_x, ip_y, at, ...
         'kind', 'nearest', 'assume_sorted', true), @() s.call(at); ...
         'interpn', @() mojolearn.interpolate.interpn(axes_, v, [0.5 0.5], 'method', 'nearest'), @() g.call([0.5 0.5]); ...
         'interpn', @() mojolearn.interpolate.interpn(axes_, v, [0.5 0.5], 'method', 'linear'), ...
         @() g.call([0.5 0.5], 'method', 'linear'); ...
         'interpn', @() mojolearn.interpolate.interpn(axes_, v, [0.5 0.5], 'method', 'nearest'), ...
         @() g.call([0.5 0.5], 'method', [])};
for k = 1:size(pairs, 1)
    pairs{k, 2}();
    want = stub_call('stub.last').call;
    pairs{k, 3}();
    head = sprintf('function interpolate.%s\n', pairs{k, 1});
    check(strncmp(want, head, numel(head)) && strcmp(stub_call('stub.last').call, want), pairs{k, 1});
end
check(isequal(s.x, ip_x) && ~isfield(s, 'derivative'), 'what interp1d holds');
refused = false;
try
    mojolearn.interpolate.interp1d(ip_x, ip_y, 'kinds', 'nearest');
catch
    refused = true;
end
check(refused, 'a wrong name is refused at construction');
end

function t_interpolator_object_changed()
% lane w785: a method that changes what the object holds (set_yi) answers the changed object, which then makes the calls of
% one made with the new values; the first one stays as it is
ip_x = [0; 1; 3];
z = [5; 6; 8];
at = [0.5; 2];
one = mojolearn.interpolate.BarycentricInterpolator(ip_x, [0; 10; 30]);
fresh = mojolearn.interpolate.BarycentricInterpolator(ip_x, z);
one.call(at);
old = stub_call('stub.last').call;
fresh.call(at);
want = stub_call('stub.last').call;
head = sprintf('function interpolate.barycentric_interpolate\n');
check(strncmp(want, head, numel(head)) && ~strcmp(want, old), 'an object made with other values');
other = one.set_yi(z);
made = stub_call('stub.last').call;
head = sprintf('function interpolate.barycentric_weights\n');
check(strncmp(made, head, numel(head)) && ~isempty(strfind(made, sprintf('\narray yi '))), 'set_yi''s call');
other.call(at);
check(strcmp(stub_call('stub.last').call, want) && isequal(other.yi, z), 'the changed object''s call');
one.call(at);
check(strcmp(stub_call('stub.last').call, old), 'the first object stays as it is');
end

function t_nonlinear_constraint()
% lane w819: NonlinearConstraint's program goes as its handle, a side as one number or one a value (infinite ones too),
% keep_feasible as given
g = mojolearn.UserObjective('program', 'g.prog');
rule = mojolearn.NonlinearConstraint('fun', g, 'lb', 1.5, 'ub', [2 Inf], 'keep_feasible', true); %#ok<NASGU>
rec = stub_call('stub.last').call;
must(rline(rec, 'value fun'), 'kind=ESTIMATOR');
must(rline(rec, 'value lb'), 'number=1.5');
must(rline(rec, 'value ub'), ' count=2');
must(rline(rec, 'value keep_feasible'), 'kind=BOOL');
end

function t_object_as_its_array()
% lane w813: a BFGS object is its strategy where a function takes an array
rule = mojolearn.optimize.BFGS();
mojolearn.optimize.rosen(rule.strategy);
want = stub_call('stub.last').call;
mojolearn.optimize.rosen(rule);
head = sprintf('function optimize.rosen\n');
check(strncmp(want, head, numel(head)) && strcmp(stub_call('stub.last').call, want), 'an object as its array');
% lane w819: a k-d tree, which holds no fit, is the points it was made of
points = [0 1; 2 3];
mojolearn.optimize.rosen(points);
want = stub_call('stub.last').call;
mojolearn.optimize.rosen(mojolearn.spatial.KDTree(points));
check(strcmp(stub_call('stub.last').call, want), 'a tree as its points');
end

function t_path_object()
% lane w1325: a control path is its coefficients where cdeint takes a path, and its knots and its interpolation go with
% them; one of the two that the call gives itself stands
field = mojolearn.UserObjective('program', 'g.prog');
path = mojolearn.cde.LinearInterpolation([0; 1; 3]);
z0 = [1; 2];
t = [0; 2];
mojolearn.cde.cdeint(path.X, field, z0, t, 'grid_points', path.grid_points, 'interpolation', 'linear');
want = stub_call('stub.last').call;
mojolearn.cde.cdeint(path, field, z0, t);
rec = stub_call('stub.last').call;
head = sprintf('function cde.cdeint\n');
check(strncmp(rec, head, numel(head)), 'a path as the first argument of cdeint');
must(rline(rec, 'value func'), 'kind=ESTIMATOR');
heads = {'array X', 'array grid_points', 'value interpolation'};
for k = 1:numel(heads)
    check(strcmp(rline(rec, heads{k}), rline(want, heads{k})), ['the path''s own ' heads{k}]);
end
must(rline(rec, 'value interpolation'), 'text=linear');
mojolearn.cde.cdeint(path, field, z0, t, 'grid_points', [4; 5; 6; 7], 'interpolation', 'cubic');
rec = stub_call('stub.last').call;
must(rline(rec, 'array grid_points'), 'sum=22');
must(rline(rec, 'value interpolation'), 'text=cubic');
end

function t_written_arrays_are_copies()
% lanes w682b / w701: an array the core writes goes as an array only the call holds (Model.fresh_arrays), a stated-shape
% one (Model.shaped: MATLAB holds a (2, 3, 1) array 2 x 3) under its stated shape: an "overwrite" one zeros in C order,
% a read-then-written one a copy of its values; any other argument as it was
spec = struct('inplace', {{'t', 'g'}}, 'overwrite', {{'t'}});
x = single([1 2 3; 4 5 6]);
s = mojolearn.Model.shaped(x, [2 3 1]);
[a, written] = mojolearn.Model.fresh_arrays({'t', 'g', 'v'}, {s, s, s}, spec);
check(isequal(a{1}.data, zeros(2, 3, 'single')) && isequal(a{1}.shape, [2 3 1]) && a{1}.c_order, 'an overwrite one is zeros');
check(isequal(a{2}.data, x) && isequal(a{2}.shape, [2 3 1]) && ~a{2}.c_order, 'a read one is its copy');
check(isequal(a{3}, s) && isequal(written, [false true false]), 'an array the core only reads goes as given');
end

function t_sparse_x_transform_and_fit_transform()
% lane w481: a sparse X's fit_transform and transform are each ONE call with no dst and a RESULT ("out dst=0
% result=1" in the stand-in's record), op FIT (with the fit output) and op TRANSFORM, answered sparse from the RESULT's
% parts (the stand-in's canned group "sparse_same"); fit_transform sent op FIT with no fit output, a plain fit
X = sparse([1 1 2], [1 3 2], [1 2 3], 2, 3);
want = [0.5 0 1.5; 0 2.5 0];
m = mojolearn.Log1pTransformer();
out = m.fit_transform(X);
rec = stub_call('stub.last').call;
check(strncmp(rec, sprintf('member op=3\n'), 12), rec);
check(strcmp(rline(rec, 'out'), 'out dst=0 result=1'), rec);
check(issparse(out) && isequal(full(out), want), 'fit_transform of a sparse X answers the sparse matrix');
check(m.IsFitted, 'fit_transform leaves the model fitted');
out = m.transform(X);
rec = stub_call('stub.last').call;
check(strncmp(rec, sprintf('member op=9\n'), 12), rec);
check(strcmp(rline(rec, 'out'), 'out dst=0 result=1'), rec);
check(issparse(out) && isequal(full(out), want), 'transform of a sparse X answers the sparse matrix');
end
