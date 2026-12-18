% SPDX-License-Identifier: Apache-2.0
% SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
%
% The MATLAB and Octave install check (tools/ops/install_checks.sh): a script run from a fresh directory into which the
% package directory was copied and its MEX built (`addpath`, `build_mojolearn`, as matlab/README.md says for a
% checkout), over the release's core library (MOJOLEARN_LIB_DIR); and, from toolbox_check.m beside it, in a clean MATLAB
% into which the release's toolbox file was installed (.github/workflows/matlab-toolbox.yml). One small fit and predict over the
% real library, the same fit in every language's install check: KMeans with 2 clusters and seed 0 over the 6 rows
% below. It prints what the library says it is (runtime_report: its version, vendor and schema hash), the column it
% runs on and the predicted rows; exit 1 on an error or when the prediction is not one label per row.
status = 1;
try
    X = [0 0; 0 1; 1 0; 10 10; 10 11; 11 10];   % 6 rows, 2 features
    m = mojolearn.KMeans('n_clusters', 2, 'random_state', 0);
    m.fit(X);
    labels = m.predict(X);
    report = mojolearn.runtime_report();
    % the package answers a JSON output as its text, a char row (+mojolearn/Model.m text_value); bytes are read as the
    % same text, never as disp's numbers
    if isa(report, 'uint8')
        report = char(report(report ~= 0));
    end
    if ~ischar(report)
        error('mojolearn:install_check', 'runtime_report''s value is a %s, not its JSON text', class(report));
    end
    report = reshape(report, 1, []);
    c = mojolearn.Model.column();
    fprintf('INSTALL_CHECK report %s\n', report);
    fprintf('INSTALL_CHECK column device=%s vendor=%s numeric_mode=%s\n', char(c.device), char(c.vendor), ...
            char(c.numeric_mode));
    fprintf('INSTALL_CHECK rows %d\n', numel(labels));
    if numel(labels) == 6
        status = 0;
    end
catch err
    fprintf('INSTALL_CHECK error: %s\n', err.message);
end
exit(status);
