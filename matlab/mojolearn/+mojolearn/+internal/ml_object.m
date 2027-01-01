function o = ml_object(name, args)
%ML_OBJECT  An object that holds a fit (scipy.interpolate's classes): a struct of what it holds and of its methods.
%   o = ml_object('interpolate.CubicSpline', {x, y, 'bc_type', 'natural'}) calls the object's fit once and keeps its
%   outputs and the arguments its methods take; then o.call(t), o.derivative(), o.c. Each method is one call of a public
%   function with them; nothing is computed here. The data: ml_object_data.m, from the manifest's "objects".
row = mojolearn.internal.ml_object_data(name);
if ~isempty(row.takes_frozen) && ~isempty(args) && isstruct(args{1})  % (a distribution itself in the place of its name)
    if isfield(args{1}, 'law') && ~isstruct(args{1}.law)
        o = args{1};  % an object already: what it holds is its law
        return;
    end
    args = lawed(args, row.takes_frozen, name);
end
given = taken(args, row.takes, {}, [name '()']);
held = struct();
for k = 1:numel(row.holds)
    if isfield(given, row.holds{k})
        held.(row.holds{k}) = given.(row.holds{k});
    end
end
held = ruled(held, row.defaults, given, false);
if ~isempty(row.fit)
    pairs = cell(1, 0);
    for k = 1:numel(row.fit_takes)
        if isfield(given, row.fit_takes{k})
            pairs = [pairs, {row.fit_takes{k}, given.(row.fit_takes{k})}]; %#ok<AGROW>
        end
    end
    [names, outs] = asked(row.fit, pairs);
    held = kept(held, row, names, outs);
end
o = made(row.makes, held);
end

function pairs = lawed(args, text, where)
% The name-value pairs for a frozen distribution given in the place of its name (make_distribution(mojolearn.stats.gamma.
% frozen(2, 'loc', 1))): its name as `text`, and what it holds under the arguments its `law` names.
if ~isfield(args{1}, 'law')
    error('mojolearn:TypeError', '%s takes a distribution of one variable', where);
end
law = args{1}.law;
[pos, names, values] = mojolearn.Model.split_args(args{1}.args, where);
names = [law.names(1:numel(pos)), names];
values = [pos, values];
pairs = [{text, law.name}, args(2:end)];
for k = 1:numel(names)  % small-loop(what it holds)
    pairs = [pairs, {law.targets{strcmp(law.names, names{k})}, values{k}}]; %#ok<AGROW>
end
end

function given = taken(args, takes, required, where)
% The arguments by name: the leading ones that are not text by position, then name-value pairs.
[pos, names, values] = mojolearn.Model.split_args(args, where);
if numel(pos) > numel(takes)
    error('mojolearn:TypeError', '%s takes %d positional arguments but %d were given', where, numel(takes), numel(pos));
end
names = [takes(1:numel(pos)), names];
values = [pos, values];
bad = setdiff(names, takes);
if ~isempty(bad)
    error('mojolearn:TypeError', '%s got an unexpected keyword argument ''%s''', where, bad{1});
end
if numel(unique(names)) < numel(names)
    error('mojolearn:TypeError', '%s got one argument twice', where);
end
missing = setdiff(required, names);
if ~isempty(missing)
    error('mojolearn:TypeError', '%s missing its argument ''%s''', where, missing{1});
end
given = struct();
for k = 1:numel(names)
    given.(names{k}) = values{k};
end
end

function [names, outs] = asked(path, pairs)
entry = mojolearn.internal.ml_function_spec(path);
[names, outs] = mojolearn.Model.call_function_all(path, entry.spec, pairs{:});
end

function held = kept(held, row, names, outs)
% The outputs that a row's fit, or a method's function, leaves in the object (`row`: the row or the method).
for k = 1:numel(row.keeps)
    value = outs{find(strcmp(names, row.keeps{k}), 1)};
    if any(strcmp(row.numbers, row.keeps{k}))
        value = int64(value(1));
    end
    held.(row.keeps{k}) = value;
end
end

function held = ruled(held, rules, seen, over)
% What an argument that was not given is: the first rule about it that holds ({param, value, when, is} a row).
done = {};
for k = 1:size(rules, 1)
    param = rules{k, 1};
    if any(strcmp(done, param)) || (~over && isfield(held, param) && ~isempty(held.(param)))
        continue;
    end
    if ~isempty(rules{k, 3}) && ~(isfield(seen, rules{k, 3}) && ischar(seen.(rules{k, 3})) ...
            && strcmp(seen.(rules{k, 3}), rules{k, 4}))
        continue;
    end
    held.(param) = rules{k, 2};
    done{end + 1} = param; %#ok<AGROW>
end
end

function o = made(kind, held)
data = mojolearn.internal.ml_object_data(kind);
o = held;
o.ml_kind = kind;  % (which object it is, for its base class and class tests: mojolearn.sparse.isspmatrix)
if ~isempty(data.given)  % (the held array that is the object where a function takes one: Model.given_object)
    o.ml_given = held.(data.given);
end
if ~isempty(data.beside)  % (and what goes with it there, {argument, value; ..}: Model.beside_objects)
    goes = data.beside(:, [1 3]);
    for k = 1:size(goes, 1)  % small-loop(what goes with one object)
        if ~isempty(data.beside{k, 2})
            goes{k, 2} = held.(data.beside{k, 2});
        end
    end
    o.ml_beside = goes;
end
for k = 1:numel(data.methods)
    m = data.methods{k};
    o.(m.name) = @(varargin) called(kind, held, m, varargin);
end
end

function varargout = called(kind, held, m, args)
% A method: what it holds, then its own arguments; one that is also held stands for the held one unless it is [].
if m.varargs  % (s.call(X, Y): the coordinate arrays of the one list the method takes, then its values by name)
    lead = find([~cellfun(@isnumeric, args), true], 1) - 1;
    if lead > 1
        args = [{args(1:lead)}, args(lead + 1:end)];
    end
end
mine = taken(args, m.own, m.required, [kind '.' m.name '()']);
names = m.held(cellfun(@(n) isfield(held, n), m.held));
values = cellfun(@(n) held.(n), names, 'UniformOutput', false);
for k = 1:numel(m.own)
    if ~isfield(mine, m.own{k}) || (any(strcmp(m.falls, m.own{k})) && isempty(mine.(m.own{k})))
        continue;
    end
    j = find(strcmp(names, m.targets{k}), 1);
    if isempty(j)
        j = numel(names) + 1;
        names{j} = m.targets{k};
    end
    values{j} = mine.(m.own{k});
end
if isempty(m.answers) && ~isempty(m.sets)
    asks = ruled(cell2struct(values(:), names(:), 1), m.sets, struct(), false);  % (derivative(x) is of order 1)
    names = fieldnames(asks)';
    values = struct2cell(asks)';
end
pairs = [names; values];
[onames, outs] = asked(m.path, pairs(:)');
if ~isempty(m.answers)
    % another object: what this one holds less what the method drops, the method's own arguments where they stand for held
    % ones (set_yi's yi), what its rules say, and its outputs
    changed = rmfield(held, m.drops(cellfun(@(n) isfield(held, n), m.drops)));
    for k = 1:numel(m.replaces)
        j = find(strcmp(names, m.replaces{k}), 1);
        if ~isempty(j)
            changed.(m.replaces{k}) = values{j};
        end
    end
    varargout{1} = made(m.answers, kept(ruled(changed, m.sets, held, true), m, onames, outs));
elseif numel(outs) == 1
    varargout{1} = outs{1};
else
    varargout{1} = mojolearn.Model.fields_struct(onames, outs);
end
end
