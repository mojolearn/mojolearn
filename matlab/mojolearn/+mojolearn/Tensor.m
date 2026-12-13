% SPDX-License-Identifier: Apache-2.0
%
% Tensor.m: a tensor of an ops Session (or of a block's session), hand-written runtime part of the MATLAB adapter
% (lane wire-gen, 2026-12-07; docs/plans/WIRE_WAVE1_CONTRACT.md G2, the schema grammar C52). It holds the session model
% and the core's id of the tensor, nothing else: every operation of the session takes and returns these, the values
% live in the core until the session's numpy method reads them back. Model.m call_rich makes them from a method's
% "tensor" / "tensors" outputs and hands their ids back (mojolearn.Model.rich_value).
classdef Tensor

    properties (SetAccess = private)
        % The session model the tensor belongs to (a mojolearn.Model).
        Session = []
        % The core's id of the tensor in that session (int64).
        Id = int64(0)
    end

    methods
        function t = Tensor(session, id)
            % mojolearn.Tensor(session, id): the tensor `id` of `session` (made by the session's methods).
            if nargin == 0
                return;
            end
            t.Session = session;
            t.Id = int64(id);
        end

        function disp(t)
            fprintf('  mojolearn tensor %d\n', t.Id);
        end
    end
end
