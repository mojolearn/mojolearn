classdef Error < MException
%ERROR  A refusal of the Mojolearn core that carries named values besides its message.
%   The identifier is 'mojolearn:' and the refusal's class word ('mojolearn:UnsupportedModel'), the message the core's
%   words, and Fields a struct of the values the refusal carries (an import refusal's source: err.Fields.source; an
%   import refused construct by construct: err.Fields.problems, an n x 3 cell {name, op ([] for a value), why} in
%   graph order).
%   A refusal without such values is a plain MException with the same identifier and message.
%   MATLAB only: GNU Octave has no MException class to extend, so under Octave this class is never made and a refusal
%   keeps its values as the message's "@<name>: <value>" lines after the core's words, with the same identifier.
%
%   try
%       m = mojolearn.importers.import_onnx('model.onnx');
%   catch err
%       disp(err.Fields.source)
%   end

    properties (SetAccess = private)
        Fields = struct()   % the refusal's named values, by name
    end

    methods
        function obj = Error(id, msg, fields)
            obj@MException(id, '%s', msg);
            if nargin >= 3 && isstruct(fields)
                obj.Fields = fields;
            end
        end
    end
end
