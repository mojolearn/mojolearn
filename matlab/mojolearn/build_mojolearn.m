function out = build_mojolearn(varargin)
%BUILD_MOJOLEARN  Build the Mojolearn MEX gateway (MATLAB: mex; GNU Octave: mkoctfile --mex).
%
%   build_mojolearn            builds +mojolearn/+internal/mojolearn_mex.<mexext> from private/mojolearn_mex.c
%   build_mojolearn('-v')      the same, with the compiler's command lines shown
%   build_mojolearn('-relocatable')  the MEX of the toolbox file (matlab/package_toolbox.m): no library directory
%                              written into it (no paths header, no rpath); it finds the core library at load through
%                              MOJOLEARN_LIB_DIR, which the package sets to the toolbox's own lib/<arch>/ when the
%                              variable is not set (+mojolearn/Model.m `toolbox_library`). Only the header is read.
%   path = build_mojolearn(...) the path of the built MEX file
%
%   It reads, as the other Mojolearn adapters do:
%     MOJOLEARN_CAPI_DIR         the directory of mojolearn_core.h (the repository's src/capi/; default: <repo>/src/capi)
%     MOJOLEARN_LIB_DIR          the directory of libmojolearn_core (.so / .dylib; default: <repo>/build/capi)
%     MOJOLEARN_RUNTIME_LIB_DIR  the directory of libKGENCompilerRTShared and libAsyncRTMojoBindings, which
%                                libmojolearn_core loads by @rpath (default: <repo>/.pixi/envs/default/lib)
%   The two library directories are written into the MEX (a header beside the source, and the MEX's rpaths: on
%   Linux old-style DT_RPATH, --disable-new-dtags, as the Go and C++ adapters do), so a MATLAB session finds the
%   core library without setting anything; the same environment variables, set when MATLAB starts, win over them,
%   and MOJOLEARN_LIB_NAME (or mojolearn.Model.use) chooses a GPU column or the fast mode. The MEX opens the core
%   library itself (dlopen) when the first model is made: it does not link against it.
%
%   The MEX goes into the subpackage +mojolearn/+internal, beside the generated helpers, and the runtime calls it by
%   its full name (mojolearn.internal.mojolearn_mex): GNU Octave does not search +mojolearn/private from a classdef
%   method of the package (MATLAB does), and a full name resolves in both.
%
%   Linux and macOS. The MEX uses the C Matrix API only (no C++ MEX API, no interleaved-complex API), so the same
%   source builds under MATLAB and under Octave.

here = fileparts(mfilename('fullpath'));
repo = fileparts(fileparts(here));
verbose = any(strcmp(varargin, '-v'));
relocatable = any(strcmp(varargin, '-relocatable'));
octave = exist('OCTAVE_VERSION', 'builtin') > 0;
if ispc
    error('mojolearn:build', 'build_mojolearn: Linux and macOS only (the gateway loads the core library with dlopen)');
end

capi = env_dir('MOJOLEARN_CAPI_DIR', fullfile(repo, 'src', 'capi'));
libdir = env_dir('MOJOLEARN_LIB_DIR', fullfile(repo, 'build', 'capi'));
rtdir = env_dir('MOJOLEARN_RUNTIME_LIB_DIR', fullfile(repo, '.pixi', 'envs', 'default', 'lib'));
if ~exist(fullfile(capi, 'mojolearn_core.h'), 'file')
    error('mojolearn:build', 'build_mojolearn: no mojolearn_core.h in %s: set MOJOLEARN_CAPI_DIR', capi);
end
if ismac
    ext = '.dylib';
else
    ext = '.so';
end
if ~relocatable && ~exist(fullfile(libdir, ['libmojolearn_core' ext]), 'file')
    warning('mojolearn:build', ['build_mojolearn: no libmojolearn_core%s in %s (MOJOLEARN_LIB_DIR): the MEX is built, ' ...
                                'and loads the library from MOJOLEARN_LIB_DIR when a model is made'], ext, libdir);
end

src = fullfile(here, 'private', 'mojolearn_mex.c');
outdir = fullfile(here, '+mojolearn', '+internal');
if ~exist(outdir, 'dir')
    mkdir(outdir);
end
if relocatable
    % (the toolbox's MEX: no directory of this machine in it; the gateway's defaults stay empty, so it loads only
    % from MOJOLEARN_LIB_DIR, and the Mojo runtime from MOJOLEARN_RUNTIME_LIB_DIR or else from beside the core library)
    paths = {};
    rpath = {};
    libdir = '(MOJOLEARN_LIB_DIR at load)';
    rtdir = '(beside the core library)';
else
    % the directories the MEX was built against, as C string literals
    fid = fopen(fullfile(here, 'private', 'mojolearn_mex_paths.h'), 'w');
    if fid < 0
        error('mojolearn:build', 'build_mojolearn: cannot write %s', fullfile(here, 'private', 'mojolearn_mex_paths.h'));
    end
    fprintf(fid, '/* written by build_mojolearn.m; not committed */\n');
    fprintf(fid, '#define ML_DEFAULT_LIB_DIR "%s"\n', c_text(libdir));
    fprintf(fid, '#define ML_DEFAULT_RUNTIME_LIB_DIR "%s"\n', c_text(rtdir));
    fclose(fid);
    paths = {'-DML_HAVE_PATHS'};
    rpath = {['-Wl,-rpath,' libdir], ['-Wl,-rpath,' rtdir]};
    if ~ismac
        rpath = [{'-Wl,--disable-new-dtags'}, rpath];
    end
end
if ~ismac
    rpath = [rpath, {'-ldl'}];
end
if octave
    args = [{'--mex', '-o', fullfile(outdir, 'mojolearn_mex'), ['-I' capi]}, paths, {'-DML_OCTAVE'}, ...
            rpath, {src}];
    if verbose
        args = [{'-v'}, args];
    end
    [output, status] = mkoctfile(args{:});
    if status ~= 0
        error('mojolearn:build', 'build_mojolearn: mkoctfile failed:\n%s', output);
    end
    built = fullfile(outdir, 'mojolearn_mex.mex');
else
    args = [{'-outdir', outdir, '-output', 'mojolearn_mex', ['-I' capi]}, paths];
    linker = rpath(~strcmp(rpath, '-ldl'));
    if ~isempty(linker)
        args{end + 1} = sprintf('LDFLAGS=$LDFLAGS %s', strjoin(linker, ' '));
    end
    if ~ismac
        args{end + 1} = '-ldl';
    end
    if verbose
        args = [{'-v'}, args];
    end
    mex(args{:}, src);
    built = fullfile(outdir, ['mojolearn_mex.' mexext]);
end
fprintf('build_mojolearn: built %s (header %s, library %s, runtime %s)\n', built, capi, libdir, rtdir);
addpath(here);
if nargout > 0
    out = built;
end
end

function d = env_dir(name, fallback)
% The directory an environment variable names, else the repository's default.
d = getenv(name);
if isempty(d)
    d = fallback;
end
end

function t = c_text(s)
% A path as the inside of a C string literal.
t = strrep(strrep(s, '\', '\\'), '"', '\"');
end
