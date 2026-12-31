function out = package_toolbox(release_version, output, mexdir, libdirs)
%PACKAGE_TOOLBOX  The Mojolearn toolbox file (.mltbx) for File Exchange and the Add-On Explorer, made by MATLAB itself.
%
%   file = package_toolbox(version, output, mexdir, libdirs)
%
%   version  the release's version, digits and dots ('0.9.2'): the toolbox's version
%   output   the .mltbx file to write
%   mexdir   a directory holding <arch>/mojolearn_mex.<mexext> for every platform of libdirs, each built by real
%            MATLAB's mex with build_mojolearn('-relocatable') against the header of the release's own native archive,
%            and beside it <arch>/matlab_release.txt, the release that built it (version('-release')), which must be
%            the release running this function
%   libdirs  {arch, lib directory; ...}: for 'glnxa64' (required) and 'maca64' (when its MEX was built), the lib/
%            directory of the release's core native archive of that platform, unpacked (tools/ops/native_archive.py
%            archive; its VERSION one level up). The toolbox supports exactly the platforms named here.
%
%   What the toolbox holds (and nothing else: no test, no build script, no C source, no other language, no history):
%     +mojolearn/                the package, as matlab/mojolearn/+mojolearn is in the release's commit, with the
%                                prebuilt MEX file of each platform in +mojolearn/+internal (mojolearn_mex.mexa64,
%                                .mexmaca64)
%     lib/glnxa64/, lib/maca64/  the CPU core library of each platform with its family units, the Mojo runtime
%                                libraries, the selector and its columns.json, byte for byte from the native archive;
%                                the GPU libraries are left out (Metal on macOS; NVIDIA and AMD are separate archives)
%     lib/models/                the packaged verify models of the native archive (MNIST-12, MobileNet V3 Small,
%                                BERT-Tiny and their notices), once, where the core looks: beside lib/<arch>/
%     lib/catalog/               the catalog of the public operations, of the native archive, once, beside them
%     LICENSE, NOTICE            the repository's
%     licenses/                  the licence texts NOTICE names (packaging/licenses/, the Unicode data's)
%     mojolearn_getting_started.m  a short example (`edit mojolearn_getting_started`)
%   The package finds lib/<arch>/ itself when MOJOLEARN_LIB_DIR is not set (+mojolearn/Model.m toolbox_library).
%
%   Run by .github/workflows/matlab-toolbox.yml (docs/release/MATLAB.md); it needs MATLAB R2023a or later
%   (matlab.addons.toolbox.ToolboxOptions).
%
%   THE MINIMUM MATLAB RELEASE. The package's own code needs R2018b: Model.m's `datetime(..., 'ConvertFrom',
%   'epochtime', 'Epoch', ..., 'TicksPerSecond', 1e9)` (Model.m `datetimes`; TicksPerSecond came in R2018b), above the
%   double-quoted string literal `""` (Model.m `table_in`, R2017a), `string`/`isstring`, `table`, `categorical`,
%   `containers.Map` and `matlab.lang.makeValidName` (all R2017a or older). It uses no `arguments` block (R2019b) and
%   no `dictionary` (R2022b): the same files run under GNU Octave. The MEX files decide more: a MEX file is loaded by the
%   release that built it and later ones, not promised by earlier ones, and macOS on Apple silicon has a native MATLAB
%   only from R2023b (mexext mexmaca64). So the toolbox's minimum is the release running this function, and every MEX
%   file must have been built by that same release (its matlab_release.txt; refused otherwise): the workflow's input
%   matlab_release, R2024b by default, never below R2024b (the first release whose
%   bundled libstdc++ on Linux loads the core library).
%
%   macOS: the CPU libraries are linked for macOS 11.0, and the Mojo runtime they load supports macOS 15 and later
%   (tools/ops/macos_floor.py SUPPORTED_RUNTIME_FLOOR); a toolbox cannot state a macOS minimum, so the description does.
%
%   THE IDENTIFIER below is written once and never changed: File Exchange and the Add-On Explorer know the toolbox,
%   and offer its updates, by it.

TOOLBOX_ID = 'c5a1e7d2-6b3f-4e8a-9d41-7f2c0b8e3a56';
% the platforms the release builds a CPU core library for (the product has no Windows library)
PLATFORMS = {'glnxa64', 'mexa64'; 'maca64', 'mexmaca64'};

if exist('matlab.addons.toolbox.ToolboxOptions', 'class') ~= 8
    error('mojolearn:package', 'package_toolbox: this MATLAB has no matlab.addons.toolbox.ToolboxOptions (R2023a or later)');
end
release_version = char(release_version);
if isempty(regexp(release_version, '^\d+(\.\d+){0,3}$', 'once'))
    error('mojolearn:package', ['package_toolbox: the toolbox version must be digits and dots (a release''s version, ' ...
                                'not a development build''s): ''%s'''], release_version);
end
here = fileparts(mfilename('fullpath'));
repo = fileparts(here);
output = char(output);
mexdir = char(mexdir);
if ~iscell(libdirs) || size(libdirs, 2) ~= 2 || ~all(ismember(libdirs(:, 1), PLATFORMS(:, 1))) ...
        || numel(unique(libdirs(:, 1))) ~= size(libdirs, 1) || ~any(strcmp(libdirs(:, 1), 'glnxa64'))
    error('mojolearn:package', ['package_toolbox: libdirs must name glnxa64, and maca64 or nothing else, each ' ...
                                'once (of %s)'], strjoin(PLATFORMS(:, 1)', ', '));
end
carried = PLATFORMS(ismember(PLATFORMS(:, 1), libdirs(:, 1)), :);   % (in PLATFORMS' order)

stage = fullfile(tempname(), 'mojolearn');
mkdir(stage);
cleanup = onCleanup(@() rmdir(fileparts(stage), 's'));

% the package, then the prebuilt MEX of each platform in place of any built in the checkout
copy_or_fail(fullfile(here, 'mojolearn', '+mojolearn'), fullfile(stage, '+mojolearn'));
internal = fullfile(stage, '+mojolearn', '+internal');
old = dir(fullfile(internal, 'mojolearn_mex.*'));
for k = 1:numel(old)   % (the few build outputs a checkout may hold: .gitignore's)
    delete(fullfile(internal, old(k).name));
end
for p = 1:size(carried, 1)   % (one or two platforms)
    arch = carried{p, 1};
    built = fullfile(mexdir, arch, ['mojolearn_mex.' carried{p, 2}]);
    if ~exist(built, 'file')
        error('mojolearn:package', 'package_toolbox: no %s MEX file (%s)', arch, built);
    end
    check_mex_release(fullfile(mexdir, arch, 'matlab_release.txt'), arch);
    copy_or_fail(built, internal);
    libdir = char(libdirs{strcmp(libdirs(:, 1), arch), 2});
    check_version(libdir, release_version);
    copy_cpu_library(libdir, fullfile(stage, 'lib', arch));
end
% THE PACKAGED VERIFY MODELS (audit w526a): the native archive's models/ (MNIST-12, MobileNet V3 Small, BERT-Tiny and
% their notices), ONCE, at lib/models: the core reads them from <its lib directory>/../models (lib/<arch>/.. here;
% src/core/verify_scratch.mojo verify_models_path), so mojolearn.verify finds them on every platform the toolbox carries.
% The two platforms' archives carry the same bytes; the first one's are copied.
models = fullfile(fileparts(char(libdirs{1, 2})), 'models');
if ~exist(models, 'dir')
    error('mojolearn:package', 'package_toolbox: %s has no models directory (%s): not a core native archive', ...
          char(libdirs{1, 2}), models);
end
copy_or_fail(models, fullfile(stage, 'lib', 'models'));
% THE CATALOG of the public operations (mojolearn.catalog.search and describe read it), beside the models in the archive
% and here: <a library directory>/../catalog
copy_or_fail(fullfile(fileparts(models), 'catalog'), fullfile(stage, 'lib', 'catalog'));
% (the archive has every language's views; the toolbox carries its own language's)
languages = fullfile(stage, 'lib', 'catalog', 'languages');
views = dir(languages);
for k = 1:numel(views)
    if views(k).isdir && ~any(strcmp(views(k).name, {'.', '..', 'matlab'}))
        rmdir(fullfile(languages, views(k).name), 's');
    end
end
if ~exist(fullfile(languages, 'matlab', 'language.json'), 'file')
    error('mojolearn:package', 'package_toolbox: the catalog of %s has no views of MATLAB', fileparts(models));
end
copy_or_fail(fullfile(repo, 'LICENSE'), stage);
copy_or_fail(fullfile(repo, 'NOTICE'), stage);
% the licence texts NOTICE names (audit w986a): the compression libraries' and the Unicode data's
copy_or_fail(fullfile(repo, 'packaging', 'licenses'), fullfile(stage, 'licenses'));
copy_or_fail(fullfile(repo, 'docs', 'licenses', 'UNICODE-LICENSE.txt'), fullfile(stage, 'licenses'));
copy_or_fail(fullfile(here, 'mojolearn_getting_started.m'), stage);

if size(carried, 1) == 2
    where = 'Linux x86-64 and macOS 15 or later on Apple silicon';
else
    where = 'Linux x86-64';
end
opts = matlab.addons.toolbox.ToolboxOptions(stage, TOOLBOX_ID);
opts.ToolboxName = 'Mojolearn';
opts.ToolboxVersion = release_version;
opts.Summary = 'Bitwise-Identical Machine Learning Across GPU and CPU Vendors';
opts.Description = sprintf(['By default, Mojolearn produces bitwise-identical training and inference results across Apple ' ...
    'M-series, NVIDIA and AMD GPUs and Arm and x86-64 CPUs. This goes beyond same-device determinism. ' ...
    'Two GPUs can each produce repeatable results and still disagree with each other. Mojolearn ' ...
    'offers over 100 machine learning algorithms, including neural networks, classification, ' ...
    'regression, clustering, gradient boosting, time series analysis and statistical methods. Train ' ...
    'and evaluate models in MATLAB and GNU Octave through the MEX interface. No Python installation ' ...
    'is required. Mojolearn puts laptop and desktop GPUs to work on classical machine learning. In a ' ...
    'benchmark on an M4 MacBook, Mojolearn trained gradient-boosted decision trees over 3× as fast ' ...
    'per tree as CatBoost running on the CPU. Mojolearn also offers a fast mode for faster training ' ...
    'and inference without guaranteeing bitwise identity across devices. ' ...
    'This toolbox carries the CPU library ' ...
    'for %s; for a GPU, set MOJOLEARN_LIB_DIR to the lib directory of the release''s native archives. Start ' ...
    'with: edit mojolearn_getting_started'], where);
opts.AuthorName = 'Andrew Hendel';
opts.ToolboxMatlabPath = string(stage);
opts.MinimumMatlabRelease = ['R' version('-release')];
% THE PLATFORM FLAGS (w498a). A flag is set only where this release's ToolboxOptions has it, so no release stops the
% packaging over a name. MathWorks' ToolboxOptions (R2023a on) has SupportedPlatforms fields Win64, Glnxa64, Maci64 and
% MatlabOnline; R2026a removed Maci64 for Mac (MATLAB no longer runs on Intel Macs). No release has a Maca64 field: the
% one macOS flag (Maci64 through R2025b, Mac from R2026a) is the toolbox's macOS, which on R2023b and later includes
% Apple silicon (the lane's Maca64 flag failed the packaging on every release whenever the macOS MEX was built).
% Each carried platform takes the first of its candidate fields this release has; none found: a line says the toolbox
% carries the platform's files undeclared, and the packaging goes on.
FLAGS = struct('glnxa64', {{'Glnxa64'}}, 'maca64', {{'Mac', 'Maca64', 'Maci64'}});
if isprop(opts, 'SupportedPlatforms')
    platforms = opts.SupportedPlatforms;
    names = fieldnames(platforms);
    for k = 1:numel(names)   % (a handful of platform flags)
        platforms.(names{k}) = false;
    end
    for p = 1:size(carried, 1)   % (one or two platforms)
        candidates = FLAGS.(carried{p, 1});
        flag = candidates(isfield(platforms, candidates));
        if isempty(flag)
            fprintf('TOOLBOX_UNDECLARED %s: this MATLAB''s ToolboxOptions.SupportedPlatforms has none of %s\n', ...
                    carried{p, 1}, strjoin(candidates, ', '));
        else
            platforms.(flag{1}) = true;
        end
    end
    opts.SupportedPlatforms = platforms;
else
    fprintf('TOOLBOX_UNDECLARED %s: this MATLAB''s ToolboxOptions has no SupportedPlatforms\n', ...
            strjoin(carried(:, 1)', ' '));
end
opts.OutputFile = output;
matlab.addons.toolbox.packageToolbox(opts);

info = dir(output);
if isempty(info)
    error('mojolearn:package', 'package_toolbox: MATLAB wrote no %s', output);
end
fprintf('TOOLBOX_PLATFORMS %s\n', strjoin(carried(:, 1)', ' '));
fprintf('package_toolbox: %s, Mojolearn %s, MATLAB %s or later, %s, %.1f MB\n', ...
        output, release_version, opts.MinimumMatlabRelease, where, info.bytes / 1e6);
out = output;
end

function copy_or_fail(src, dst)
[ok, msg] = copyfile(src, dst);
if ~ok
    error('mojolearn:package', 'package_toolbox: cannot copy %s to %s: %s', src, dst, msg);
end
end

function check_mex_release(file, arch)
% the MEX file of ARCH was built by this MATLAB release (the toolbox's minimum: a MEX file is loaded by the release that
% built it and later ones)
if ~exist(file, 'file')
    error('mojolearn:package', 'package_toolbox: the %s MEX names no MATLAB release (no %s)', arch, file);
end
got = strtrim(fileread(file));
if ~strcmp(got, version('-release'))
    error('mojolearn:package', ['package_toolbox: the %s MEX was built by MATLAB R%s and this is R%s: the toolbox''s ' ...
                                'minimum release must be the release that built its MEX files'], arch, got, ...
          version('-release'));
end
end

function check_version(libdir, release_version)
% the archive's VERSION (one level above its lib/) is the toolbox's version
file = fullfile(fileparts(libdir), 'VERSION');
if ~exist(file, 'file')
    error('mojolearn:package', 'package_toolbox: %s is not the lib directory of a native archive (no %s)', libdir, file);
end
got = strtrim(fileread(file));
if ~strcmp(got, release_version)
    error('mojolearn:package', 'package_toolbox: %s is of version %s, not %s', libdir, got, release_version);
end
end

function copy_cpu_library(libdir, dst)
% Every file of the archive's lib/ but the GPU columns' libraries: a column of columns.json whose vendor is not 'cpu'
% (its front) and every unit of units.json whose front is one of them. Byte for byte (copyfile); columns.json and
% units.json stay whole: the selector skips a listed library whose file is absent (adapters/select/mojolearn_select.c).
columns = json_items(fullfile(libdir, 'columns.json'), 'columns');
gpu = {};
for k = 1:numel(columns)   % (a few columns)
    if ~strcmp(columns{k}.vendor, 'cpu')
        gpu{end + 1} = columns{k}.file; %#ok<AGROW>
    end
end
units = json_items(fullfile(libdir, 'units.json'), 'units');
leave = gpu;
for k = 1:numel(units)   % (the family units of every column)
    if any(strcmp(units{k}.front, gpu))
        leave{end + 1} = units{k}.file; %#ok<AGROW>
    end
end
% (2026-12-15) the archive's lib/ also holds what other languages build against, which the toolbox never uses: the C++
% CMake package (cmake/), the Mojo API's package (mojo/) and the selector's program form (mojolearn_select, run by
% the adapters that link when they are built; MATLAB opens the core at run time through libmojolearn_select)
% and the Metal probe the choice of a Metal library loads (metal_probe.metallib), with the Metal libraries left out
other = {'cmake', 'mojo', 'mojolearn_select', 'metal_probe.metallib'};
mkdir(dst);
files = dir(libdir);
kept = 0;
for k = 1:numel(files)   % (the archive's lib/ entries)
    name = files(k).name;
    if any(strcmp(name, {'.', '..'})) || any(strcmp(name, leave)) || any(strcmp(name, other))
        continue;
    end
    if files(k).isdir
        copy_or_fail(fullfile(libdir, name), fullfile(dst, name));   % (a subdirectory of lib/, whole)
    else
        copy_or_fail(fullfile(libdir, name), dst);
    end
    kept = kept + 1;
end
cpu = columns(cellfun(@(c) strcmp(c.vendor, 'cpu'), columns));
if isempty(cpu) || ~exist(fullfile(dst, cpu{1}.file), 'file')
    error('mojolearn:package', 'package_toolbox: %s has no CPU core library (columns.json)', libdir);
end
fprintf('package_toolbox: %s: %d files kept, %d GPU files left out\n', libdir, kept, numel(leave));
end

function items = json_items(file, field)
% the list FIELD of a JSON file as a cell of structs (jsondecode gives a struct array, or a cell when the items' fields
% differ)
if ~exist(file, 'file')
    error('mojolearn:package', 'package_toolbox: no %s', file);
end
doc = jsondecode(fileread(file));
items = doc.(field);
if isstruct(items)
    items = num2cell(items);
end
end
