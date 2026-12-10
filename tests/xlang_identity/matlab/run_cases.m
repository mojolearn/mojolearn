function run_cases(cases_dir, out_dir)
%RUN_CASES  THE MATLAB RUNNER OF THE CROSS-LANGUAGE IDENTITY CASES (lane matlab-adapter; the contract:
%   verification/records/cross_language_identity/README.md, ~/mojolearn-evidence/briefs-20261206/b3-common.md).
%
%   run_cases(cases_dir, out_dir)
%       octave --no-gui --eval "addpath('tests/xlang_identity/matlab'); run_cases('<cases_dir>', '<out_dir>')"
%       matlab -batch "addpath('tests/xlang_identity/matlab'); run_cases('<cases_dir>', '<out_dir>')"
%
%   Reads <cases_dir>/cases.json (jsondecode: MATLAB R2016b+, GNU Octave 7+) and its raw little-endian inputs
%   (row-major, shape and dtype in cases.json). Every case is made through the PUBLIC generated MATLAB class
%   (mojolearn.<Estimator>(name, value, ...); an int parameter as int64, a float one as Model.as_float where it is
%   whole, so each reaches the core as the kind cases.json states), fitted with m.fit / m.fit_transform, its outputs
%   read with m.predict / m.predict_proba / m.transform and its attributes as the class's properties (fit_transform
%   fits the model in place: ONE fit gives the fit's output and the model the attributes are read from). Each output's
%   own words are written, never converted: its MATLAB class must be the case's dtype (the core's: the MATLAB adapter
%   returns the core's dtype unchanged), else the case fails; ROW-major (a matrix transposed back), to
%   <out_dir>/<case>.<output>.bin; <out_dir>/<case>.status is "ok" or the error's text.
%   Labels and cluster numbers are the core's, from 0, as MATLAB returns them. The runner never hashes or compares.
%
%   The library: MOJOLEARN_LIB_DIR (or the directory the MEX was built against) and, when MOJOLEARN_LIB_NAME is not
%   set, XLANG_DEVICE / XLANG_MODE (cpu | metal | sm_80 | sm_89 | gfx942; identical | fast) through
%   mojolearn.Model.use, the adapter's own device selection. Serial by nature: eight small fits. Raises at the end
%   (a nonzero exit of octave / matlab -batch) when a case failed; every case's status file is written first.

here = fileparts(mfilename('fullpath'));
repo = fileparts(fileparts(fileparts(here)));
addpath(fullfile(repo, 'matlab', 'mojolearn'));
try
    mojolearn.Model.gateway('loaded');  % the MEX is built (it makes no core call)
catch
    build_mojolearn();                  % (the driver builds nothing for MATLAB: the first run builds the MEX)
    rehash;
end
device = getenv('XLANG_DEVICE');
mode = getenv('XLANG_MODE');
if isempty(mode)
    mode = 'identical';
end
if ~isempty(device) && isempty(getenv('MOJOLEARN_LIB_NAME'))
    mojolearn.Model.use(device, mode);
end
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end
spec = jsondecode(fileread(fullfile(cases_dir, 'cases.json')));
inputs = struct();
names = fieldnames(spec.arrays);
for k = 1:numel(names)
    inputs.(names{k}) = load_array(cases_dir, spec.arrays.(names{k}));
end
cases = as_cell(spec.cases);
failures = 0;
for k = 1:numel(cases)
    c = cases{k};
    try
        run_case(c, inputs, out_dir);
        status = 'ok';
    catch err
        status = err.message;
        failures = failures + 1;
    end
    write_text(fullfile(out_dir, [c.id '.status']), status);
    if strcmp(status, 'ok')
        fprintf('xlang_matlab: %s ok\n', c.id);
    else
        fprintf('xlang_matlab: %s FAILED\n', c.id);
    end
end
% thin3-g2 (thin2-core item 6): the digest(value) cases, cases.json "digests"
digests = {};
if isfield(spec, 'digests')
    digests = as_cell(spec.digests);
end
for k = 1:numel(digests)
    d = digests{k};
    try
        run_digest(d, out_dir);
        status = 'ok';
    catch err
        status = err.message;
        failures = failures + 1;
    end
    write_text(fullfile(out_dir, [d.id '.status']), status);
    if strcmp(status, 'ok')
        fprintf('xlang_matlab: %s ok\n', d.id);
    else
        fprintf('xlang_matlab: %s FAILED\n', d.id);
    end
end
if failures > 0
    error('xlang:failed', 'xlang_matlab: %d of %d cases failed (their .status files say why)', failures, ...
          numel(cases) + numel(digests));
end
end

function run_digest(d, out_dir)
% digest(value) through the generated MATLAB function (one TREE sent: the gateway's ml_tree_node; the core writes the structure
% text and hashes it): its answer, the 64 lower-case hex digits (the JSON text decoded by the adapter), written as their
% ASCII bytes to <out_dir>/<id>.digest.bin
h = mojolearn.digest(tagged_value(d.value));
if iscell(h)
    h = h{1};
end
h = char(h);
if numel(h) ~= 64 || any(~ismember(h, '0123456789abcdef'))
    error('xlang:runner', 'xlang_matlab: %s: digest answered ''%s'', not 64 hex digits', d.id, h);
end
fid = fopen(fullfile(out_dir, [d.id '.digest.bin']), 'w');
if fid < 0
    error('xlang:runner', 'cannot write the digest of %s', d.id);
end
closer = onCleanup(@() fclose(fid));
fwrite(fid, h, 'char');
end

function v = tagged_value(t)
% A digest case's value as MATLAB holds it, from its tagged literal (cases.json "digests_about"; jsondecode's struct of
% one field, the tag): a dict a scalar struct, its fields in the given order (the case's keys are valid MATLAB names;
% an empty dict struct()), a list or a tuple a cell row (the core hashes a list and a tuple alike), a text a char row
% (char(0) kept: the TEXT leaf carries its length), an int an int64, a float a double, a bool a logical, a none [].
tag = fieldnames(t);
tag = tag{1};
x = t.(tag);
switch tag
    case 'dict'
        v = struct();
        items = as_cell(x);
        for k = 1:numel(items)
            e = items{k};  % {key; value}: jsondecode's cell of a [key, value] pair
            v.(char(e{1})) = tagged_value(e{2});
        end
    case {'list', 'tuple'}
        items = as_cell(x);
        v = cell(1, numel(items));
        for k = 1:numel(items)
            v{k} = tagged_value(items{k});
        end
    case 'text'
        v = char(x);
        v = reshape(v, 1, []);
    case 'int'
        v = int64(x);
    case 'float'
        v = double(x);
    case 'bool'
        v = logical(x);
    case 'none'
        v = [];
    otherwise
        error('xlang:runner', 'a digest value node of tag %s', tag);
end
end

function run_case(c, inputs, out_dir)
args = {};
params = as_cell(c.params);
for k = 1:numel(params)
    p = params{k};
    args(end + 1:end + 2) = {p.name, value_of(p.kind, p.value)}; %#ok<AGROW>
end
m = feval(['mojolearn.' c.estimator], args{:});
X = inputs.(c.fit.X);
y = [];
if isfield(c.fit, 'y') && ~isempty(c.fit.y)
    y = inputs.(c.fit.y);
end
if strcmp(c.fit.method, 'fit_transform')
    out = m.fit_transform(X, y);
    if isfield(c.fit, 'output')
        put(out_dir, c.id, c.fit.output, out);
    end
elseif strcmp(c.fit.method, 'fit')
    m.fit(X, y);
else
    error('xlang:runner', 'the MATLAB runner has no fit method %s', c.fit.method);
end
outputs = as_cell(c.outputs);
for k = 1:numel(outputs)
    o = outputs{k};
    if isfield(o, 'method') && ~isempty(o.method)
        Xo = inputs.(o.X);
        switch o.method
            case 'predict'
                value = m.predict(Xo);
            case 'predict_proba'
                value = m.predict_proba(Xo);
            case 'transform'
                value = m.transform(Xo);
            otherwise
                value = m.apply_method(o.method, Xo);  % (Model.m's generic call; was `apply`, renamed by the names rule)
        end
    elseif isprop(m, o.attribute)
        value = m.(o.attribute);  % the generated class's property
    else
        value = m.attribute(o.attribute);
    end
    put(out_dir, c.id, o, value);
end
end

function v = value_of(kind, value)
% a parameter of cases.json as the MATLAB value the adapter sends as that kind
switch kind
    case 'int'
        v = int64(value);
    case 'float'
        if value == round(value) && isfinite(value)
            v = mojolearn.Model.as_float(value);
        else
            v = double(value);
        end
    case 'bool'
        v = logical(value);
    case 'str'
        v = char(value);
    otherwise
        error('xlang:runner', 'the MATLAB runner has no value of kind %s', kind);
end
end

function v = load_array(cases_dir, a)
% an input: raw little-endian, row-major, as a MATLAB array of its shape (a vector as a column)
shape = double(a.shape(:)');
n = prod(shape);
fid = fopen(fullfile(cases_dir, a.file), 'r', 'ieee-le');
if fid < 0
    error('xlang:runner', 'cannot open %s', fullfile(cases_dir, a.file));
end
closer = onCleanup(@() fclose(fid));
switch a.dtype
    case 'F32'
        v = fread(fid, n, '*single');
    case 'F64'
        v = fread(fid, n, '*double');
    case 'I32'
        v = fread(fid, n, '*int32');
    case 'I64'
        v = fread(fid, n, '*int64');
    otherwise
        error('xlang:runner', 'the MATLAB runner reads no input of dtype %s', a.dtype);
end
if numel(v) ~= n
    error('xlang:runner', '%s is short', a.file);
end
if numel(shape) == 2
    v = reshape(v, shape(2), shape(1)).';
else
    v = v(:);
end
end

function put(out_dir, id, o, value)
% one output's own words, row-major, little-endian. THE RUNNER CONVERTS NO VALUE (the contract,
% verification/records/cross_language_identity/README.md): the MATLAB class the adapter returns must BE the case's dtype
% (the core's: single F32, double F64, int32 I32, int64 I64), else the case fails in words (audit-matlab: it cast to the
% case's dtype, which would hide a float32 widened or an integer read as a float)
if iscell(value)
    error('xlang:runner', 'the output %s is text, which the identity contract does not hash', o.name);
end
classes = struct('F32', 'single', 'F64', 'double', 'I32', 'int32', 'I64', 'int64');
if ~isfield(classes, o.dtype)
    error('xlang:runner', 'no exact MATLAB form for an output of dtype %s', o.dtype);
end
precision = classes.(o.dtype);
if ~isa(value, precision) || ~isreal(value)
    error('xlang:runner', 'xlang_matlab: %s.%s: the adapter returns %s, cases.json says %s', id, o.name, ...
          class(value), o.dtype);
end
if ndims(value) > 2 || (size(value, 1) > 1 && size(value, 2) > 1)
    value = permute(value, ndims(value):-1:1);
end
value = value(:);
fid = fopen(fullfile(out_dir, [id '.' o.name '.bin']), 'w', 'ieee-le');
if fid < 0
    error('xlang:runner', 'cannot write the output %s', o.name);
end
closer = onCleanup(@() fclose(fid));
fwrite(fid, value, precision);
end

function write_text(file, text)
fid = fopen(file, 'w');
if fid < 0
    error('xlang:runner', 'cannot write %s', file);
end
closer = onCleanup(@() fclose(fid));
fwrite(fid, text, 'char');
end

function c = as_cell(x)
% jsondecode gives a struct array for objects of the same fields, a cell for mixed ones
if iscell(x)
    c = x;
elseif isstruct(x)
    c = num2cell(x);
else
    c = {};
end
end
