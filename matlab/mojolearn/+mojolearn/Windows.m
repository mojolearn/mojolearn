classdef Windows < handle
    %WINDOWS  A lazy sequence of (train, test) splits: a splitter's split read a window at a time.
    %   w = splitter.split(X, ...) (a splitter whose split is answered a window at a time, LeavePOut's) gives this
    %   object: w.Count is the number of splits; while w.hasNext(), pair = w.next() is the next split as a cell
    %   {train, test} of row positions counting from 1. The splits are read from the library a window of w.Chunk at a
    %   time, as they are asked for.
    %
    %   s = mojolearn.LeavePOut('p', 2);
    %   w = s.split(X);
    %   while w.hasNext()
    %       pair = w.next();
    %       train = pair{1}; test = pair{2};
    %   end
    %
    % (Hand-written runtime, thin3-g2: the manifest's "iterated" method, generated as
    % mojolearn.Windows(obj, window, total, chunk, args) by tools/ops/adapter_templates/matlab_template.py. The count is
    % read once by the total method; the window method is called once per Chunk splits and answers them as the core's
    % (train, test) pairs, positions from 1 by the state's index base; nothing is cut or shifted here. A handle class
    % with no nested function, for GNU Octave.)

    properties (SetAccess = private)
        Count = 0   % the number of splits (the total method's answer, read once)
        Chunk = 1   % the splits read from the library per window call
    end

    properties (Access = private)
        Model
        Window = ''
        X = []
        Start = 0
        Buffer = {}
        At = 1
    end

    methods
        function obj = Windows(model, window, total, chunk, args)
            obj.Model = model;
            obj.Window = window;
            obj.Chunk = chunk;
            n = model.apply_method(total, args{:});
            if iscell(n)
                n = n{1};
            end
            obj.Count = double(n(1));
            % X: the first argument when it is not a name, else the value of the name 'X'
            if ~isempty(args) && ~(ischar(args{1}) || mojolearn.Model.is_string(args{1}))
                obj.X = args{1};
            else
                for k = 1:2:numel(args) - 1
                    if (ischar(args{k}) || mojolearn.Model.is_string(args{k})) && strcmp(char(args{k}), 'X')
                        obj.X = args{k + 1};
                    end
                end
            end
        end

        function tf = hasNext(obj)
            % true while a split is left
            tf = obj.At <= numel(obj.Buffer) || obj.Start < obj.Count;
        end

        function pair = next(obj)
            % the next split, {train, test}
            if obj.At > numel(obj.Buffer)
                if obj.Start >= obj.Count
                    error('mojolearn:Windows:done', 'no split is left: all %d were read', obj.Count);
                end
                w = obj.Model.apply_method(obj.Window, obj.X, 'start', obj.Start, 'count', obj.Chunk);
                obj.Start = obj.Start + obj.Chunk;
                if ~iscell(w) || isempty(w)
                    error('mojolearn:Windows:done', 'the library answered no split at position %d of %d', ...
                          obj.Start - obj.Chunk, obj.Count);
                end
                obj.Buffer = w(:);
                obj.At = 1;
            end
            pair = obj.Buffer{obj.At};
            obj.At = obj.At + 1;
        end
    end
end
