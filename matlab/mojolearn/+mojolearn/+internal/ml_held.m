function held = ml_held(where, places, holds, args)
%ML_HELD  The arguments a frozen distribution holds (every generated frozen.m), as they were given.
%   held = ml_held(where, places, holds, args) refuses, in Python's words, more positional arguments than `places` and a
%   name that is not one of `holds`, as SciPy's frozen object does when it is made; no value is judged here (each is the
%   function form's). `where` is the call's name in the messages.
[pos, names, ~] = mojolearn.Model.split_args(args, where);
if numel(pos) > places
    error('mojolearn:TypeError', '%s takes %d positional arguments but %d were given', where, places, numel(pos));
end
bad = setdiff(names, holds);
if ~isempty(bad)
    error('mojolearn:TypeError', '%s got an unexpected keyword argument ''%s''', where, bad{1});
end
held = args;
end
