function [texts, keys, decoded] = ml_keys(joined, segments)
%ML_KEYS  Key segments decoded by the core, each dotted path or shared table once per session.
%   [texts, keys] = mojolearn.internal.ml_keys(path) decodes the segments of a RESULT field's dotted path;
%   [texts, keys] = mojolearn.internal.ml_keys(joined, names) a shared table's keys `names` (a cell of segments),
%   `joined` their texts joined with '.' (a segment never holds a bare '.': the core writes it %2E, so the joined
%   text names one list of segments). The answer is the gateway's 'keys' (capi/mojolearn_core.h mojolearn_result_key):
%   texts the key texts, keys their values (int64, double, logical, char; [] None).
%   A path or table already decoded in this session is read from memory (one containers.Map lookup) with no MEX call,
%   as Python's _segment and R's .ml_segments keep theirs: get_params, cv_results_ and keyed attributes read in a
%   user's loop make no gateway call for a key already decoded (was: one MEX call per path or per table on every
%   read). The decoding is a function of the segments' bytes; a refusal raises and is not kept. Bounded: past 4096
%   entries the memory starts again empty. mojolearn.internal.ml_keys() with no argument empties it, and `decoded` says
%   whether this call asked the gateway (true) or read the memory (false) (both for the forms test).
persistent memo
if nargin == 0 || isempty(memo) || memo.Count >= 4096
    memo = containers.Map('KeyType', 'char', 'ValueType', 'any');
end
decoded = false;
if nargin == 0
    texts = {};
    keys = {};
    return;
end
if ~isempty(joined) && isKey(memo, joined)
    kept = memo(joined);
    texts = kept{1};
    keys = kept{2};
    return;
end
if nargin < 2
    % every '.' is a boundary, an empty segment included (as R's fixed strsplit and Python's split): strsplit's
    % default collapses 'a..b' to two segments, where a shared table {'a', '', 'b'} kept under the same joined text
    % has three
    segments = strsplit(joined, '.', 'CollapseDelimiters', false);
end
[texts, keys] = mojolearn.internal.mojolearn_mex('keys', segments);
decoded = true;
if ~isempty(joined)
    memo(joined) = {texts, keys};
end
end
