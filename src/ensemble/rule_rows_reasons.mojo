# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHY A METHOD OF A CLASS HAS NO DERIVATIVE RULE, IN WORDS (lanes w887 to w1106i; a module of its own since lane w1110e; autograd/
rule_door.mojo THE RULE INTERFACE): `rule_rows_reasons(operation, ask, made)`, asked AFTER every family, what the refusal of a
backward through an estimator's method adds where the class's family says nothing of it. Words alone: no rule, no form and no
program; it answers RULE_OP_WORDS and no other question.

WHY THEY ARE IN ONE PLACE AND NOT WITH THEIR FAMILIES: most of these classes are of families that hold no rule at all (the trees,
the neighbours, the samplers, the language models): their eight libraries would compile the rule interface to say one sentence.

WHICH UNIT COMPILES IT: `meta`, whose members are the estimators over estimators of every family (capi/split/front/autograd/
rule_rows.mojo asks it last of a class); the single library calls it from autograd/rule_rows.mojo.

A class that gets a rule gets its line in ITS family's table, and its line here loses what is no longer so.

CARE: error path only. State: none. Unsafe memory operations: none."""
from autograd.rule_door import RuleAsk, RuleMade, RULE_OP_WORDS
from autograd.rule_text import rule_cut, rule_row

#: why a class has no rule, a line a reason: the classes | the mathematics
comptime MEMBER_REASONS: StaticString = """
DecisionTreeClassifier,DecisionTreeRegressor,ExtraTreeClassifier,ExtraTreeRegressor,RandomForestClassifier,RandomForestRegressor,ExtraTreesClassifier,ExtraTreesRegressor,GradientBoosting,GradientBoostingClassifier,GradientBoostingRegressor,OrderedRMSE,AdaBoostClassifier,AdaBoostRegressor|its predict (a regressor's), its predict_proba and a booster's decision_function have rules in the fit's targets and sample weights, the splits standing; a predicted class is a place in a table, and in X every answer is constant between the thresholds
RandomTreesEmbedding,IsolationForest,ImportedTreeModel,RandomSurvivalForest,DARTRegressor,DARTClassifier|a tree's answer is constant between its thresholds: its derivative is 0 almost everywhere and does not exist on them
HistGradientBoostingClassifier,HistGradientBoostingRegressor,ExperimentalTwoLevelFeatureFreq|a sum of trees is constant between their thresholds: its derivative is 0 almost everywhere and does not exist on them
KNeighborsClassifier,KNeighborsRegressor,RadiusNeighborsClassifier,RadiusNeighborsRegressor,NearestNeighbors,KNeighborsTransformer,RadiusNeighborsTransformer,NearestCentroid,LocalOutlierFactor,KDTree,BallTree|its distances, a regressor's predict, a classifier's predict_proba, the outlier scores and the centroids' decisions have rules, the rows found standing; a predicted class, a count and a row's number are choices, constant between the ties of two distances
KNNImputer,IVFIndex,IVFPQIndex,IVFSQIndex,IVFRaBitQIndex,CagraIndex|which rows are nearest is a discrete search, whose answer jumps where two distances tie
KMeans,MiniBatchKMeans,BisectingKMeans,Birch,DBSCAN,HDBSCAN,AgglomerativeClustering,SpectralClustering,MeanShift,OPTICS,AffinityPropagation,SpectralCoclustering,SpectralBiclustering,SelfOrganizingMap,FlowSOM,Louvain,Leiden,PhenoGraph,PAGA|a cluster's label is an argmin or a search over groups: piecewise constant
Binarizer,OrdinalEncoder,OneHotEncoder,LabelEncoder,LabelBinarizer,MultiLabelBinarizer,MissingIndicator,HighlyVariableGenes,CategoricalNB,QuantileTransformer,IsotonicRegression,Pelt|the map is a table of steps, or of line pieces between the fitted data's own quantiles: its derivative changes by jumps at the data
DictionaryLearning,MiniBatchDictionaryLearning,SparseCoder|its transform and its inverse have rules on held atoms; the atoms a fit learns are the end of its own iterations
NMF|its transform with solver='cd' and its inverse have rules; W and H of a fit are not determined by X: W D and D^-1 H give one product for every positive diagonal D, and where the iterations stop is no solution a derivative can be read from
MiniBatchNMF|its inverse has a rule; its transform's multiplicative updates write no exact zero, so which components a row uses is not told, and its fit's W and H are determined by X only up to a scaling
LatentDirichletAllocation|its transform has a rule on held topics; the topics a fit learns are the end of its own iterations from a random start
Isomap,LocallyLinearEmbedding|its transform has a rule: Isomap's by n_neighbors and Euclid's metric; the embedding of a fit is eigenvectors of a graph of nearest rows, with a sign and an order that are choices of the solver
UMAP|a row's place is the end of a fixed number of random attraction and repulsion steps from its nearest fitted rows: no solution of an equation in the row
IPWEstimator,NearestNeighborMatch|the estimate of estimate_ate and estimate_att moves with the outcomes, by the weights and the pairs of the call itself; which rows are kept or matched, and the propensity a fit makes of X, are choices and the end of its iterations
DRLearner,SLearner,TLearner,XLearner|its effect in X has a rule, through its models where they are not linear; an interval is the fit's own estimate and deviation, or its resampled models', which no attribute shows, and does not read X or is not told by it
MDS,SpectralEmbedding,DiffusionMap,TSNE|the embedding of the fitted rows (embedding_) has a rule through fit(X); it is defined for those rows only: there is no map of a new row to differentiate
ClassicalMDS|the embedding is defined for the fitted rows only: there is no map of a new row to differentiate
GaussianProcessClassifier|the class probability is an integral of the logistic function over the latent normal, answered by a fixed series, not by a closed form
KernelExplainer,PermutationExplainer|its shap_values has the gradient in X of the model it explains, through that model's own predict_proba or predict, for an explainer made in this graph with a background written as numbers and no l1_reg that selects features
ARIMA,AutoARIMA,GARCH,VAR,STL,ETS,ExponentialSmoothing,Theta,AutoTheta,DynamicTheta,OptimizedTheta,DynamicOptimizedTheta,ProphetForecaster,UnobservedComponents,KaplanMeierFitter,AalenJohansenFitter|its answer continues or smooths the data it was fitted on, through that fit's own iterations: there is no map of new rows in closed form
CrostonClassic,CrostonOptimized,CrostonSBA|an observation of 0 is no demand, and the smallest change of it makes one and moves every interval: the forecast jumps at the zeros its series are made of
MCMC,HMC,NUTS,RandomWalkMetropolis,ParticleFilter,GaussianHMM,CategoricalHMM,Scrublet,RandomStream,Sobol,Halton,LatinHypercube,PoissonDisk,MultivariateNormalQMC,MultinomialQMC|its answer is a random draw, or a path through discrete states: the reference defines no gradient of it
CountVectorizer,TfidfVectorizer,HashingVectorizer,FeatureHasher,DictVectorizer,TfidfTransformer|it counts words, or weighs the stored counts of a sparse matrix: its input is no matrix of real values
CSP,SPoC,Xdawn|its transform has a rule: the filters a fit finds are eigenvectors chosen by their order over the epochs' classes, and fit_transform answers through them
LSTMRegressor,LSTMClassifier,GRURegressor,GRUClassifier,RNNRegressor,RNNClassifier,CNNClassifier|its predict (a regressor's), predict_proba, hidden_sequence and step are run as the session's own operations, whose gradient they have, for a network fitted in this graph on tensors that require none; a predicted class is a place in a table, and a score counts or averages: metrics' functions of those answers have rules
SCVI|its input is counts, whole numbers, and its fit draws from the model it trains
Mamba1DecodeSession,Mamba2DecodeSession,Mamba3DecodeSession,TransformerDecodeSession|its step, decode and forward have the gradient of the block's own forward over every token fed, for a session opened on a state that the block's allocate_state answered in this graph
LanguageModelTrainer,CausalLM,LanguageModel|its input is token ids, whole numbers, which have no gradient, and the id it picks (the largest logit, a draw) is discrete; the gradient of its weights is its own training step's: a network of mojolearn.nn's blocks, each a node, has the gradient of its float input
Program,ImportedProgram|its run, run_torch, profile, run_dynamic, run_if and while_loop are run as the operations the program holds, whose gradient they have, for inputs that are tensors of floating-point values given in the program's order; decode feeds a token back, a whole number, which has no gradient; vjp_if and vjp_while are backwards, whose gradient is a second derivative (differentiate run_if or while_loop twice); fit answers a training's result
DistributedProgram,PartitionedProgram|its parameters lie with its workers: the run of the Program it was made from is the same operations, a node with their gradient; fit and state answer a training's numbers
CauseSpecificCoxFitter|its incidence is made of every cause's baseline hazard, which no attribute of the fitter shows: a CoxPHFitter a cause, each a node, has the rules
CoxPHFitter|its hazards, survival and expectation in X have rules; a median, a percentile is one of the baseline's times: constant between the steps of X at which it moves to the next, where it jumps
CoxTimeVaryingFitter|its hazards in X have rules; its other answers are statistics of the fit
Harmony|its embedding_, R_ and cluster_centers_ have rules in the cells, through fit(X, batch), the passes of the fit one by one; it is no map of a new row, and its objective and round count are the fit's own record
IterativeImputer|its answer is the fixed point of an iteration over all rows together, not a map of each row
AlternatingLeastSquares|an entry of the ratings that is 0 is no interaction, and the smallest change of it makes one, which enters its row's equations whole: the factors jump at the zeros the ratings are made of
ComBat|its transform has a rule without continuous covariates; its fit pools every row's variance and shrinks the sites' effects by iterations
GaussianCopula,StudentTCopula,ClaytonCopula,GumbelCopula,FrankCopula|its densities and its distribution function have rules; a sample is a random draw, and a fit counts orderings
ConstantKernel,WhiteKernel,RBF,Matern,TanimotoKernel,MinMaxKernel,Sum,Product,RationalQuadratic,ExpSineSquared,DotProduct,PairwiseKernel,Exponentiation,CompoundKernel|its matrix K(X, Y), the call of the object itself, has a rule: differentiate that
VariogramModel|its variogram(h) and covariance(h) have rules: differentiate those
RANSACRegressor|its answer is its own inner estimator's, chosen on a random subset: differentiate that estimator (the node estimator_)
"""


def member_reason_words(name: String) raises -> String:
    """Why the estimator's method `name` ("KMeans.predict") has no rule; "" for a function. A class's name starts with a capital
    letter, a function's path does not. Error path only."""
    var view = name.as_bytes()
    if len(view) == 0 or Int(view[0]) < ord("A") or Int(view[0]) > ord("Z"):
        return String("")
    var dot = name.find(".")
    var row = String("")
    if rule_row(MEMBER_REASONS, String(name[byte=:dot]) if dot > 0 else name.copy(), row) >= 0:
        var parts = rule_cut(row, ord("|"))
        return String(". It runs forward only: ") + parts[1]
    return String(". An estimator's method has a rule where its fitted map has a derivative in closed form; most fits' own "
                  + "answers (fit_transform), a predicted class and a method of several arrays have none")


def rule_rows_reasons(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The words of a method no family said anything of (module note), appended as every family's words are."""
    if operation == RULE_OP_WORDS and made.text.byte_length() == 0:
        made.text = member_reason_words(ask.name)
    return False
