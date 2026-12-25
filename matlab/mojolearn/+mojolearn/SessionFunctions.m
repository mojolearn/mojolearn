% SPDX-License-Identifier: Apache-2.0
%
% SessionFunctions.m: the library's functions on a session's tensors, hand-written runtime part of the MATLAB adapter
% (lane w885, 2026-12-25). It holds the session and the path so far, nothing else: the generated Session.m answers one
% for each module, top-level function and estimator, a name read from it goes one step down, and a call is Model.m
% session_function.
classdef SessionFunctions
    %SESSIONFUNCTIONS  The library's functions by their references' names: s.signal is SciPy's signal module.
    %   spec = s.fft.rfft(x, 'n', 8);  [peaks, heights] = s.signal.find_peaks(power, 'height', 0.5);  pca = s.PCA();
    %   The arguments go as every function of the package takes them (the leading ones that are not text by position,
    %   then name-value pairs), with a tensor of the session wherever the reference takes an array.

    properties (Access = private)
        Session = []
        Path = ''
    end

    methods
        function f = SessionFunctions(session, path)
            if nargin == 0
                return;
            end
            f.Session = session;
            f.Path = path;
        end

        function varargout = subsref(f, s)
            path = f.Path;
            k = 1;
            while k <= numel(s) && strcmp(s(k).type, '.')
                path = [path '.' s(k).subs]; %#ok<AGROW>
                k = k + 1;
            end
            if k > numel(s)
                varargout = {mojolearn.SessionFunctions(f.Session, path)};
                return;
            end
            if ~strcmp(s(k).type, '()')
                error('mojolearn:TypeError', '%s is a function of the library: call it, s.%s(x)', path, path);
            end
            [varargout{1:max(nargout, 1)}] = f.Session.session_function(path, s(k).subs);
            if k < numel(s)
                varargout = {subsref(varargout{1}, s(k + 1:end))};
            end
        end

        function n = numArgumentsFromSubscript(~, ~, ~)
            % (MATLAB: one value unless the caller asks for several)
            n = 1;
        end

        function disp(f)
            fprintf('  mojolearn %s of a Session\n', f.Path);
        end
    end
end
