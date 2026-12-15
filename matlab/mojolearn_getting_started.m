%% Getting started with Mojolearn in MATLAB
% Mojolearn's estimators and functions are classes and functions of the package |mojolearn|. Each takes the
% parameters its scikit-learn counterpart takes, as name-value pairs; |[]| is Python's None. Nothing is computed in
% MATLAB: the Mojolearn core library fits, predicts and transforms.

%% Cluster
X = [0 0; 0 1; 1 0; 10 10; 10 11; 11 10];
m = mojolearn.KMeans('n_clusters', 2, 'random_state', 0);
m.fit(X);                       % fits in place and returns the model
labels = m.predict(X)           % int32 labels, one per row
centers = m.cluster_centers_    % fitted attributes are properties

%% Classify text labels
clf = mojolearn.RandomForestClassifier('n_estimators', 10, 'random_state', 1);
clf.fit(X, {'low'; 'low'; 'low'; 'high'; 'high'; 'high'});
clf.predict([0 0.5; 10.5 10.5])
clf.classes_

%% A function
s = mojolearn.metrics.r2_score([1 2 3], [1 2 2.5])

%% Where it runs
% This toolbox carries the CPU library for Linux x86-64 and macOS on Apple silicon. |mojolearn.Model.column()| says
% which library the session loaded. For a GPU, unpack the release's native archives (the core archive of your
% platform, and on Linux the NVIDIA or AMD archive over it) and point MATLAB at their lib directory before the first
% model of the session:
%
%   setenv('MOJOLEARN_LIB_DIR', '/path/to/mojolearn-<version>/lib')
%   mojolearn.Model.use('sm_89', 'identical')   % or let Mojolearn choose the GPU it finds
mojolearn.Model.column()

%% Save and load a fitted model
bytes = m.save_model();
again = mojolearn.Model.load_model(bytes, 'KMeans');
again.predict(X)
