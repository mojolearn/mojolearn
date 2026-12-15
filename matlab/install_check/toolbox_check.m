function toolbox_check(file)
% SPDX-License-Identifier: Apache-2.0
%
%TOOLBOX_CHECK  The toolbox file's install check (.github/workflows/matlab-toolbox.yml, job `install`): FILE, the
%   release's .mltbx, installed into a clean MATLAB with matlab.addons.install, nothing of the checkout on the path and
%   no MOJOLEARN_* variable set; the installed package must load the library the toolbox carries (lib/<arch>/ beside
%   its +mojolearn), on the CPU; then the program every language's install check runs (install_check.m: KMeans with 2
%   clusters and seed 0 over 6 rows, fit and predict, the library's runtime_report), which exits MATLAB with its
%   status. Any refusal here is an error (the workflow's step fails).
for name = {'MOJOLEARN_LIB_DIR', 'MOJOLEARN_RUNTIME_LIB_DIR', 'MOJOLEARN_LIB_NAME', 'MOJOLEARN_CAPI_DIR'}
    if ~isempty(getenv(name{1}))
        error('mojolearn:toolbox_check', '%s is set (%s): the check is of a clean MATLAB', name{1}, getenv(name{1}));
    end
end
if ~isempty(which('mojolearn.Model'))
    error('mojolearn:toolbox_check', 'a Mojolearn package is on the path before the install: %s', which('mojolearn.Model'));
end
info = matlab.addons.install(file, true);
fprintf('INSTALL_CHECK toolbox %s %s %s\n', char(info.Name(1)), char(info.Version(1)), char(info.Identifier(1)));
model = which('mojolearn.Model');
if isempty(model)
    error('mojolearn:toolbox_check', 'the installed toolbox put no mojolearn package on the path');
end
root = fileparts(fileparts(model));
workspace = getenv('GITHUB_WORKSPACE');
if ~isempty(workspace) && strncmp(root, workspace, numel(workspace))
    error('mojolearn:toolbox_check', 'mojolearn.Model resolves to the checkout (%s), not the installed toolbox', model);
end
c = mojolearn.Model.column();
lib = char(c.path);
if ~strcmp(char(c.device), 'cpu') || ~strncmp(lib, root, numel(root))
    error('mojolearn:toolbox_check', 'the session loaded %s (device %s), not the CPU library under the toolbox''s %s', ...
          lib, char(c.device), root);
end
fprintf('INSTALL_CHECK toolbox library %s (MATLAB R%s, %s)\n', lib, version('-release'), computer('arch'));
install_check
end
