classdef Error < MException
%ERROR  A refusal of the Mojolearn core that carries named values besides its message.
%   The identifier is 'mojolearn:' and the refusal's class word ('mojolearn:UnsupportedModel'), the message the core's
%   words, and Fields a struct of the values the refusal carries (an import refusal's source: err.Fields.source; an
%   import refused construct by construct: err.Fields.problems, an n x 3 cell {name, op ([] for a value), why} in
%   graph order).
%   Code is what the refusal is, for a program: the core's stable identifier ('INVALID_ARGUMENT', 'NOT_FITTED', ...);
%   Fields.operation, Fields.argument, Fields.reason, Fields.supported and Fields.see say more, '' where the refusal
%   states none. An input the gateway itself refuses has the identifier 'mojolearn:adapter' and a Code, no other Fields.
%   MATLAB only: GNU Octave has no MException class to extend, so under Octave this class is never made and a refusal
%   keeps its values as the message's "@<name>: <value>" lines after the core's words, with the same identifier; what it
%   is, mojolearn.Model.error_details() answers there.
%
%   try
%       m = mojolearn.importers.import_onnx('model.onnx');
%   catch err
%       disp(err.Fields.source)
%   end

    properties (SetAccess = private)
        Fields = struct()   % the refusal's named values, by name
    end

    properties (Dependent)
        Code                % what the refusal is: 'INVALID_ARGUMENT', 'NOT_FITTED', ... ('INTERNAL' when it says none)
    end

    methods
        function code = get.Code(obj)
            code = 'INTERNAL';
            if isfield(obj.Fields, 'error') && ~isempty(obj.Fields.error)
                code = obj.Fields.error;
            end
        end

        function obj = Error(id, msg, fields)
            obj@MException(id, '%s', msg);
            if nargin >= 3 && isstruct(fields)
                obj.Fields = fields;
            end
        end
    end
end
