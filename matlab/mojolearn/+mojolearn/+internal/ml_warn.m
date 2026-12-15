function ml_warn(texts, cats)
%ML_WARN  The core's warnings, raised as MATLAB warnings with their Python warning class as the identifier.
%   (mojolearn:UserWarning, mojolearn:RuntimeWarning, ...: the class of each category code is the core's,
%   mojolearn.internal.ml_generated()'s category_words, generated from the manifest's notice_categories; any code it
%   does not name is mojolearn:Warning.)
%   A package function with a file of its own, not a static method of Model.m: the MEX raises a command's warnings
%   through mexCallMATLAB of this name, and GNU Octave's feval finds no static method by a dotted name ("feval: function
%   'mojolearn.Model.warn' not found", wave 27 matlab.log: the RNN classifier's fit and partial_fit), while it finds a
%   package function (mojolearn.internal.ml_schema_data, run_tests test_internal_helpers). Model.m calls it too: one body.
persistent words  % (read once per session: was a hand copy of the core's table here)
if isempty(words)
    c = mojolearn.internal.ml_generated();
    words = c.category_words;
end
for k = 1:numel(texts)  % driver-loop: over the call's few warnings
    word = 'Warning';
    if cats(k) >= 1 && cats(k) <= numel(words)
        word = words{cats(k)};
    end
    warning(['mojolearn:' word], '%s', texts{k});
end
end
