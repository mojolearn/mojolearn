function ml_warn(texts, cats)
%ML_WARN  The core's warnings, raised as MATLAB warnings with their Python warning class as the identifier.
%   (mojolearn:UserWarning, mojolearn:RuntimeWarning, mojolearn:UndefinedMetricWarning, mojolearn:DataConversionWarning,
%   mojolearn:DeprecationWarning, mojolearn:ComplexWarning, mojolearn:NumericProfileSpeedWarning,
%   mojolearn:FitFailedWarning: capi/mojolearn_estimators.h MOJOLEARN_NOTICE_CATEGORY_* 1 .. 8; any other mojolearn:Warning)
%   A package function with a file of its own, not a static method of Model.m: the MEX raises a command's warnings
%   through mexCallMATLAB of this name, and GNU Octave's feval finds no static method by a dotted name ("feval: function
%   'mojolearn.Model.warn' not found", wave 27 matlab.log: the RNN classifier's fit and partial_fit), while it finds a
%   package function (mojolearn.internal.ml_schema_data, run_tests test_internal_helpers). Model.m calls it too: one body.
words = {'UserWarning', 'RuntimeWarning', 'UndefinedMetricWarning', 'DataConversionWarning', ...
         'DeprecationWarning', 'ComplexWarning', 'NumericProfileSpeedWarning', 'FitFailedWarning'};
for k = 1:numel(texts)  % driver-loop: over the call's few warnings
    word = 'Warning';
    if cats(k) >= 1 && cats(k) <= numel(words)
        word = words{cats(k)};
    end
    warning(['mojolearn:' word], '%s', texts{k});
end
end
