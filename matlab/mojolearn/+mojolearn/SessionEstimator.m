% SPDX-License-Identifier: Apache-2.0
%
% SessionEstimator.m: an estimator of an ops Session, hand-written runtime part of the MATLAB adapter (lane w897,
% 2026-12-25). It holds the session, the class's name and the tensor that is the estimator now, nothing else: a name read
% from it is a fitted attribute, read at once, or a method of the class, called through Model.m session_function.
classdef SessionEstimator < handle
    %SESSIONESTIMATOR  An estimator whose methods take and answer the tensors of a session.
    %   pca = s.PCA('n_components', 3);  pca.fit(x);  z = pca.transform(x);  pca.components_
    %   The class, its methods, its arguments and its fitted attributes are those of the estimator of that name; each call is
    %   a node of the session, and what is fitted is a value of the session, which a saved program carries.

    properties (Access = private)
        Session = []
        Class = ''
        State = []
    end

    methods
        function m = SessionEstimator(session, class_name, state)
            if nargin == 0
                return;
            end
            m.Session = session;
            m.Class = class_name;
            m.State = state;
        end

        function t = session_tensor(m, t)
            % The tensor that is the estimator now; with a second argument, the one it is from here on.
            if nargin > 1
                m.State = t;
            end
            t = m.State;
        end

        function varargout = subsref(m, s)
            if ~strcmp(s(1).type, '.')
                error('mojolearn:TypeError', 'an estimator of a session is asked by name, m.transform(x)');
            end
            if strcmp(s(1).subs, 'session_tensor')
                varargout = {builtin('subsref', m, s)};
                return;
            end
            path = [m.Class '.' s(1).subs];
            schema = mojolearn.Model.schema_of(m.Class);
            % (feature_names_in_: every class's, the names of the columns it was fitted on; no class's own list has it)
            if any(strcmp(schema.attributes, s(1).subs)) || strcmp(s(1).subs, 'feature_names_in_')
                v = m.Session.session_function(path, {}, m);
                rest = s(2:end);
            elseif numel(s) > 1 && strcmp(s(2).type, '()')
                [varargout{1:max(nargout, 1)}] = m.Session.session_function(path, s(2).subs, m);
                if numel(s) == 2
                    return;
                end
                v = varargout{1};
                rest = s(3:end);
            else
                error('mojolearn:TypeError', '%s is a method: call it, m.%s(x)', path, s(1).subs);
            end
            if ~isempty(rest)
                v = subsref(v, rest);
            end
            varargout = {v};
        end

        function n = numArgumentsFromSubscript(~, ~, ~)
            % (MATLAB: one value unless the caller asks for several)
            n = 1;
        end

        function disp(m)
            fprintf('  mojolearn %s of a Session\n', m.Class);
        end
    end
end
