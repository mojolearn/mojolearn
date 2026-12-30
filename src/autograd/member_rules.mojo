# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF ESTIMATOR NODES (lane w887, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)): the
gradient of a FITTED map with respect to its input X, one line of text a method, written as a program of session operations
with autograd/function_rule_kit.mojo. The fitted numbers a rule needs are the state's own attributes, read by estimator
nodes of the rule's forward program (autograd/member_node.mojo), so there is no second reader of a state and no copy of an
estimator's mathematics: G is the gradient of the answer Y, and

  over      Y = (X - a) / s          dX = G / s
  times     Y = X s + a              dX = G s
  project   Y = (X - m) C^T          dX = G C            (C has one row an answer's column; whitened: G / sqrt(v) first)
  expand    Y = X C + m              dX = G C^T          (whitened: times sqrt(v))
  linear    Y = h(Z), Z = X W^T + b  dX = (G * h'(Z)) W, h by its link:
      identity       h' = 1
      exp            h' = Y
      tweedie        exp, or the identity where the class's own rule for `link` and `power` says so
      logistic       two classes: dZ = (G1 - G0) Y0 Y1; more: dZ = Y (G - sum(G Y)) (sigmoid, softmax)
      log_logistic   two classes: dZ = G1 P0 - G0 P1; more: dZ = G - P sum(G), P = exp(Y)
      sigmoid        dZ = G Y (1 - Y), each output its own
  net       a layer's own backward (autograd/member_rules_nets.mojo)
  stated    the method's own formula, its derivative by autograd/function_rule_state.mojo (autograd/member_rules_stated.mojo)
  score     a number made of another method's answers: that method's line after the score's own derivative; distance the
            norm of a matrix less the fitted covariance (autograd/member_rules_score.mojo)

The other forms are other modules': Gaussian densities, distances, elementwise maps, networks and an affine map whose
matrix is asked of the state autograd/member_rules_maps.mojo's; kernels, kernel objects and kernel densities
member_rules_kernels.mojo's; copulas, the tensor sketch, the spherical transforms and the variogram models
member_rules_smooth.mojo's; the gradient through a fit member_rules_fit.mojo's.

A LINE is: the methods | the form | the fitted attribute that is s, C or W | the construction parameters the rule reads |
the link. The parameters: with_std and with_scaling (False: the scaler does not divide, dX = G), whiten, clip with
feature_range or the bounds -1 and 1, max_value (with zero_center on both sides, else above only) and clip_bounds (a clipped
value is constant: dX = 0 there and on the bound), link and power. A "#" marks what no parameter holds
(autograd/member_node.mojo `member_rule_values`): "#name" the length of a fitted attribute; "#over limit name" 1 where every
value of the fitted attribute is above the limit (autograd/member_kernel_text.mojo `member_all_over`), a condition on the
state alone, so it is decided when the rule is bound and no recorded call computes it; "#args" stands where the call names
parameters of its own (`fn_member_params`).

NO RULE, so that a backward that needs one is refused by name before a gradient is written: every method that is not here
(a map that is piecewise constant or drawn at random has no derivative and never gets one: MEMBER_REASONS says which
mathematics); a fit's own answer (fit_transform), but for a scaler's (form `scaled`: the function preprocessing.scale and its
kin, autograd/function_rules_served.mojo) and for a transform its fit does not enter (log1p, asinh, a row's norm); an X that is no matrix, but for the spherical transforms' grids and a
variogram's distances; a setting given as a tensor (autograd/member_node.mojo) that no rule reads.

CARE: `fn_member_find` is one pass over the table's text, once per node per session; the programs are built once per node,
set of shapes and set of parameters. A recorded call of a ruled method pays one attribute read per attribute its rule
names (one call of the library, of the attribute's size), and nothing when no gradient is asked. State: none. Unsafe
memory operations: none."""
from std.memory import bitcast
from core.member_schema_types import SchemaValue
from autograd.function_rule_kit import RuleCall, RuleBuild, RULE_GT, RULE_LT
from autograd.function_rules_expr import rule_cut, rule_row
from autograd.member_rule_kit import (
    member_read as _read, member_keep as _keep, member_kept, member_class_pull, member_pair_pull, member_over,
    member_refuse, member_setting_refuse, member_link_of, member_link_pull,
)
from autograd.member_rules_maps import member_map_rule
from autograd.member_rules_fit import member_fit_rule, MEMBER_FIT_SETTINGS
from autograd.function_rules_served import served_scale  # audit w1097a (it imports no rule of an estimator but the maps')
from autograd.member_rules_nets import member_net_rule, member_net_words
from autograd.member_rules_kernels import member_diagonal_rule, member_object_rule
from autograd.member_rules_smooth import member_sphere_rule, member_variogram_rule
from autograd.member_rules_score import (  # lane w1106
    member_distance_rule, member_score_inner, member_score_programs, member_score_x,
)
from autograd.member_rules_stated import member_stated_rule  # lane w1106
from autograd.member_rules_series import member_series_words  # lane w1106d
from autograd.nn_cbw import _fnv

#: the rules' numbers in the table of autograd/function_rules.mojo: FN_RULE_MEMBER_FIRST + the line
comptime FN_RULE_MEMBER_FIRST = 9000
comptime FN_RULE_MEMBER_LAST = 9999

comptime MEMBER_RULES: StaticString = """
StandardScaler.transform|over|scale_|with_std,with_mean,#over 0.0 var_|
StandardScaler.inverse_transform|times|scale_|with_std|
MinMaxScaler.transform|times|scale_|clip,feature_range|
MinMaxScaler.inverse_transform|over|scale_||
MaxAbsScaler.transform|over|scale_|clip|
MaxAbsScaler.inverse_transform|times|scale_||
RobustScaler.transform|over|scale_|with_scaling|
RobustScaler.inverse_transform|times|scale_|with_scaling|
ClippedStandardScaler.transform|over|scale_|max_value,zero_center|
PCA.transform|project|components_|whiten,svd_solver,#over 1.0e-10 singular_values_|
IncrementalPCA.transform|project|components_|whiten,#over 0.0 explained_variance_|
PCA.inverse_transform|expand|components_|whiten,#over 1.0e-10 singular_values_|
IncrementalPCA.inverse_transform|expand|components_|whiten|
TruncatedSVD.transform,FastICA.transform,GaussianRandomProjection.transform,SparseRandomProjection.transform,NeighborhoodComponentsAnalysis.transform|project|components_||
TruncatedSVD.inverse_transform,NMF.inverse_transform,MiniBatchNMF.inverse_transform|expand|components_||
FastICA.inverse_transform|project|mixing_||
LinearRegression.predict|linear|coef_|fit_intercept,positive|identity
Ridge.predict|linear|coef_|alpha,fit_intercept,positive|identity
RidgeCV.predict,Lasso.predict,LassoCV.predict,ElasticNet.predict,ElasticNetCV.predict|linear|coef_||identity
MultiTaskLasso.predict,MultiTaskLassoCV.predict,MultiTaskElasticNet.predict,MultiTaskElasticNetCV.predict|linear|coef_||identity
Lars.predict,LarsCV.predict,LassoLars.predict,LassoLarsCV.predict,LassoLarsIC.predict,OrthogonalMatchingPursuit.predict,OrthogonalMatchingPursuitCV.predict|linear|coef_||identity
BayesianRidge.predict,ARDRegression.predict,HuberRegressor.predict,TheilSenRegressor.predict,QuantileRegressor.predict,QNRegressor.predict|linear|coef_||identity
SGDRegressor.predict,PassiveAggressiveRegressor.predict,LinearSVR.predict,PLSRegression.predict,PLSCanonical.predict,CCA.predict|linear|coef_||identity
LogisticRegression.decision_function,LogisticRegressionCV.decision_function,RidgeClassifier.decision_function,RidgeClassifierCV.decision_function|linear|coef_||identity
LinearSVC.decision_function,SGDClassifier.decision_function,Perceptron.decision_function,PassiveAggressiveClassifier.decision_function|linear|coef_||identity
LinearDiscriminantAnalysis.decision_function,SGDOneClassSVM.decision_function|linear|coef_||identity
LogisticRegression.predict_proba,LogisticRegressionCV.predict_proba,LinearDiscriminantAnalysis.predict_proba|linear|coef_||logistic
LogisticRegression.predict_log_proba,LogisticRegressionCV.predict_log_proba,LinearDiscriminantAnalysis.predict_log_proba|linear|coef_||log_logistic
PoissonRegressor.predict,GammaRegressor.predict|linear|coef_||exp
TweedieRegressor.predict|linear|coef_|link,power|tweedie
SGDClassifier.predict_proba|linear|coef_|loss|logistic
SGDClassifier.predict_log_proba|linear|coef_|loss|log_logistic
BernoulliRBM.transform|linear|components_||sigmoid
LogisticRegressionPropensityModel.predict|linear|coef_|clip_bounds|sigmoid
LinearDiscriminantAnalysis.transform,FactorAnalysis.transform,KernelCenterer.transform,CoxPHFitter.predict_log_partial_hazard|matrix|||identity
PLSRegression.transform,PLSCanonical.transform,CCA.transform,PLSSVD.transform,PLSRegression.inverse_transform,PLSCanonical.inverse_transform,CCA.inverse_transform|matrix|||identity
SparsePCA.transform,SparsePCA.inverse_transform,MiniBatchSparsePCA.transform,MiniBatchSparsePCA.inverse_transform|matrix|||identity
GaussianRandomProjection.inverse_transform,SparseRandomProjection.inverse_transform,FeatureAgglomeration.inverse_transform|matrix|||identity
FeatureAgglomeration.transform|matrix||pooling_func|identity
VarianceThreshold.transform,SelectKBest.transform,SelectPercentile.transform,SelectFpr.transform,SelectFdr.transform,SelectFwe.transform,GenericUnivariateSelect.transform|matrix|||identity
VarianceThreshold.inverse_transform,SelectKBest.inverse_transform,SelectPercentile.inverse_transform,SelectFpr.inverse_transform,SelectFdr.inverse_transform,SelectFwe.inverse_transform,GenericUnivariateSelect.inverse_transform|matrix|||identity
RFE.transform,RFECV.transform,SelectFromModel.transform,SequentialFeatureSelector.transform,RFE.inverse_transform,RFECV.inverse_transform,SelectFromModel.inverse_transform,SequentialFeatureSelector.inverse_transform|matrix|||identity
SimpleImputer.transform|matrix||missing_values|kept
CoxPHFitter.predict_partial_hazard|matrix|predict_log_partial_hazard||exp
MultinomialNB.predict_joint_log_proba,ComplementNB.predict_joint_log_proba|matrix||alpha|identity
MultinomialNB.predict_proba,ComplementNB.predict_proba|matrix|predict_joint_log_proba|alpha|softmax
MultinomialNB.predict_log_proba,ComplementNB.predict_log_proba|matrix|predict_joint_log_proba|alpha|log_softmax
BernoulliNB.predict_joint_log_proba|matrix||binarize,alpha|identity
BernoulliNB.predict_proba|matrix|predict_joint_log_proba|binarize,alpha|softmax
BernoulliNB.predict_log_proba|matrix|predict_joint_log_proba|binarize,alpha|log_softmax
RegressOut.transform|same|||
Cholesky.solve|solve|||
KMeans.transform,MiniBatchKMeans.transform,BisectingKMeans.transform|centres|cluster_centers_||
Birch.transform|centres|subcluster_centers_||
EmpiricalCovariance.mahalanobis,ShrunkCovariance.mahalanobis,LedoitWolf.mahalanobis,OAS.mahalanobis,GraphicalLasso.mahalanobis,GraphicalLassoCV.mahalanobis|quadratic|location_||1
MinCovDet.mahalanobis,EllipticEnvelope.mahalanobis|quadratic|location_||1
EllipticEnvelope.decision_function,EllipticEnvelope.score_samples|quadratic|location_||-1
PCA.score_samples,FactorAnalysis.score_samples|quadratic|mean_||-0.5
SVC.decision_function,NuSVC.decision_function,SVR.predict,NuSVR.predict|kernel|support_vectors_|kernel,degree,coef0,#support_vectors_|machine
SVC.predict_proba,NuSVC.predict_proba|kernel|support_vectors_|kernel,degree,coef0,#support_vectors_|platt
SVC.predict_log_proba,NuSVC.predict_log_proba|kernel|support_vectors_|kernel,degree,coef0,#support_vectors_|log_platt
OneClassSVM.decision_function,OneClassSVM.score_samples|kernel|support_vectors_|kernel,degree,coef0,#support_vectors_|one_class
KernelRidge.predict|kernel|X_fit_|kernel,gamma,degree,coef0,#X_fit_|ridge
KernelPCA.transform|kernel|X_fit_|kernel,gamma,degree,coef0,#X_fit_|components
Nystroem.transform|kernel|components_|kernel,gamma,degree,coef0,kernel_params,#components_|map
GaussianProcessRegressor.predict|kernel|X_train_|kernel,#X_train_|process
SVGP.predict|kernel|Z_|lengthscale,kernel_variance,#Z_|inducing
LabelPropagation.predict_proba,LabelSpreading.predict_proba|kernel|X_|kernel,gamma,#X_|labels
GaussianNB.predict_joint_log_proba|normal||#theta_|naive joint
GaussianNB.predict_proba|normal||#theta_|naive softmax
GaussianNB.predict_log_proba|normal||#theta_|naive log_softmax
GaussianMixture.predict_proba,BayesianGaussianMixture.predict_proba|normal||covariance_type,#means_|mixture softmax
GaussianMixture.score_samples,BayesianGaussianMixture.score_samples|normal||covariance_type,#means_|mixture sum
QuadraticDiscriminantAnalysis.predict_joint_log_proba|normal||#means_|discriminant joint
QuadraticDiscriminantAnalysis.decision_function|normal||#means_|discriminant pair
QuadraticDiscriminantAnalysis.predict_proba|normal||#means_|discriminant softmax
QuadraticDiscriminantAnalysis.predict_log_proba|normal||#means_|discriminant log_softmax
KernelDensity.score_samples|density||kernel,metric,#_fit_X,#_sample_weight|
Log1pTransformer.transform,Log1pTransformer.fit_transform|curve||base|log1p
ArcsinhTransformer.transform,ArcsinhTransformer.fit_transform|curve||cofactor|asinh
PowerTransformer.transform|curve||method,standardize,#anchor_|power
Normalizer.transform,Normalizer.fit_transform|curve||norm|norm
TotalCountNormalizer.transform|curve||exclude_highly_expressed|total
RBFSampler.transform|curve|||fourier
SkewedChi2Sampler.transform|curve||skewedness|skewed
AdditiveChi2Sampler.transform,AdditiveChi2Sampler.fit_transform|curve||sample_interval|additive
StandardScaler.fit_transform|scaled||with_mean,with_std|standard
MinMaxScaler.fit_transform|scaled||feature_range|range
MaxAbsScaler.fit_transform|scaled|||largest
PolynomialFeatures.transform|polynomial||degree|
SplineTransformer.transform|splines||degree,extrapolation,include_bias,handle_missing,#bsplines_|
PolynomialCountSketch.transform|sketch||degree,gamma,coef0,#indexHash_|
MLPRegressor.predict|layers||hidden_layer_sizes,activation,#text out_activation_|identity
MLPClassifier.predict_proba|layers||hidden_layer_sizes,activation,#text out_activation_,#text n_outputs_|classes
MLPClassifier.predict_log_proba|layers||hidden_layer_sizes,activation,#text out_activation_,#text n_outputs_|log_classes
GaussianCopula.logpdf,GaussianCopula.pdf|copula||corr,#args|
StudentTCopula.logpdf,StudentTCopula.pdf|copula||corr,df,#args|
ClaytonCopula.logpdf,ClaytonCopula.pdf,ClaytonCopula.cdf,GumbelCopula.logpdf,GumbelCopula.pdf,GumbelCopula.cdf,FrankCopula.logpdf,FrankCopula.pdf,FrankCopula.cdf|copula||theta,#args|
RBF.__call__,RBF.diag|object||length_scale|
Matern.__call__,Matern.diag|object||length_scale,nu|
RationalQuadratic.__call__,RationalQuadratic.diag|object||length_scale,alpha|
ExpSineSquared.__call__,ExpSineSquared.diag|object||length_scale,periodicity|
DotProduct.__call__,DotProduct.diag|object||sigma_0|
TanimotoKernel.__call__,MinMaxKernel.__call__,TanimotoKernel.diag,MinMaxKernel.diag|object||variance|
ConstantKernel.__call__,ConstantKernel.diag|object||constant_value|
WhiteKernel.__call__,WhiteKernel.diag|object||noise_level|
PairwiseKernel.__call__,PairwiseKernel.diag|object||gamma,metric,pairwise_kernels_kwargs|
Sum.__call__,Product.__call__,Sum.diag,Product.diag|object||k1,k2|
Exponentiation.__call__,Exponentiation.diag|object||kernel,exponent|
CompoundKernel.__call__,CompoundKernel.diag|object||kernels|
VariogramModel.variogram,VariogramModel.covariance|variogram||model,nu,psill,range,nugget,#variogram_model_parameters_|
RealSHT.__call__,InverseRealSHT.__call__,RealVectorSHT.__call__,InverseRealVectorSHT.__call__|sphere||grid,norm,csphase|
LayerNorm.forward|net|X||as_x
Conv1d.forward,Conv2d.forward,MaxPool1d.forward,MaxPool2d.forward,AvgPool1d.forward,AvgPool2d.forward,AdaptiveAvgPool2d.forward,AdaptiveMaxPool2d.forward,BatchNorm1d.forward,BatchNorm2d.forward,Dropout2d.forward,BasicBlock.forward|net|grad_out||as_y
GCNConv.forward,SAGEConv.forward|net|grad_out||as_y
Conv1d.transform,Conv2d.transform,MaxPool1d.transform,MaxPool2d.transform,AvgPool1d.transform,AvgPool2d.transform,AdaptiveAvgPool2d.transform,AdaptiveMaxPool2d.transform,BatchNorm1d.transform,BatchNorm2d.transform,Dropout2d.transform,BasicBlock.transform|net|grad_out||as_y
Mamba1Block.forward,Mamba2Block.forward,Mamba3Block.forward|net|y,X||as_x
TransformerBlock.forward|net|y,X|n_heads,head_dim,rope_dim,rope_scaling,rope_theta,max_positions,norm_eps,qkv_bias,o_bias,norm,norm_bias,mlp,mlp_bias,qk_norm,attn_softcap,numeric_profile|as_x
MoEBlock.forward|net|dy,x||as_x
Sequential.loss_and_grads|net|||loss
LogisticRegression.coef_,LogisticRegression.intercept_,PoissonRegressor.coef_,PoissonRegressor.intercept_,GammaRegressor.coef_,GammaRegressor.intercept_,TweedieRegressor.coef_,TweedieRegressor.intercept_|fit|||
Ridge.coef_,Ridge.intercept_,LinearRegression.coef_,LinearRegression.intercept_,Lasso.coef_,Lasso.intercept_,ElasticNet.coef_,ElasticNet.intercept_|fit|||
LinearRegression.score,Ridge.score,RidgeCV.score,Lasso.score,LassoCV.score,ElasticNet.score,ElasticNetCV.score|score|predict||r2
MultiTaskLasso.score,MultiTaskLassoCV.score,MultiTaskElasticNet.score,MultiTaskElasticNetCV.score|score|predict||r2
Lars.score,LarsCV.score,LassoLars.score,LassoLarsCV.score,LassoLarsIC.score,OrthogonalMatchingPursuit.score,OrthogonalMatchingPursuitCV.score|score|predict||r2
BayesianRidge.score,ARDRegression.score,HuberRegressor.score,TheilSenRegressor.score,QuantileRegressor.score,QNRegressor.score|score|predict||r2
SGDRegressor.score,PassiveAggressiveRegressor.score,LinearSVR.score,PLSRegression.score,PLSCanonical.score,CCA.score|score|predict||r2
SVR.score,NuSVR.score|score|predict|kernel,degree,coef0,#support_vectors_|r2
KernelRidge.score|score|predict|kernel,gamma,degree,coef0,#X_fit_|r2
GaussianProcessRegressor.score|score|predict|kernel,#X_train_|r2
SVGP.score|score|predict|lengthscale,kernel_variance,#Z_|r2
MLPRegressor.score|score|predict|hidden_layer_sizes,activation,#text out_activation_|r2
PoissonRegressor.score|score|predict||poisson
GammaRegressor.score|score|predict||gamma
PCA.score,FactorAnalysis.score|score|score_samples||mean
GaussianMixture.score,BayesianGaussianMixture.score|score|score_samples|covariance_type,#means_|mean
KernelDensity.score|score|score_samples|kernel,metric,#_fit_X,#_sample_weight|sum
EmpiricalCovariance.score,ShrunkCovariance.score,LedoitWolf.score,OAS.score,GraphicalLasso.score,GraphicalLassoCV.score,MinCovDet.score|score|mahalanobis||gaussian
KMeans.score,MiniBatchKMeans.score,BisectingKMeans.score|score|transform|n_clusters|nearest
EmpiricalCovariance.error_norm,ShrunkCovariance.error_norm,LedoitWolf.error_norm,OAS.error_norm,GraphicalLasso.error_norm,GraphicalLassoCV.error_norm,MinCovDet.error_norm,EllipticEnvelope.error_norm|distance|||
PCA.fit_transform|stated||whiten,svd_solver|scores
ClassicalMDS.fit_transform|stated||metric|scores
RobustScaler.fit_transform|stated||with_centering,with_scaling,quantile_range,unit_variance|robust
KernelCenterer.fit_transform|stated|||centred
SelectKBest.fit_transform,SelectPercentile.fit_transform,SelectFpr.fit_transform,SelectFdr.fit_transform,SelectFwe.fit_transform,GenericUnivariateSelect.fit_transform|stated|||chosen
VarianceThreshold.fit_transform,RFE.fit_transform,RFECV.fit_transform,SelectFromModel.fit_transform,SequentialFeatureSelector.fit_transform|stated|||chosen
VAR.forecast|stated||#coefs|forecast
Theta.predict,OptimizedTheta.predict,DynamicTheta.predict,DynamicOptimizedTheta.predict,AutoTheta.predict,Theta.predict_interval,OptimizedTheta.predict_interval,DynamicTheta.predict_interval,DynamicOptimizedTheta.predict_interval,AutoTheta.predict_interval,Theta.forecast,OptimizedTheta.forecast,DynamicTheta.forecast,DynamicOptimizedTheta.forecast,AutoTheta.forecast,Theta.forecast_interval,OptimizedTheta.forecast_interval,DynamicTheta.forecast_interval,DynamicOptimizedTheta.forecast_interval,AutoTheta.forecast_interval|stated||model,initial_smoothed,alpha,theta,#texts model_|theta
ETS.predict,ETS.predict_interval,ETS.forecast,ETS.forecast_interval|stated||model,damped,season_length,alpha,beta,gamma,phi,#texts model_|smoothing
ARIMA.predict,ARIMA.forecast,ARIMA.predict_interval,ARIMA.forecast_interval|stated||order,seasonal_order,trend,method,simple_differencing|arima
AutoARIMA.predict,AutoARIMA.forecast,AutoARIMA.predict_interval,AutoARIMA.forecast_interval|stated||#whole order_|arima
GARCH.forecast|stated||p,o,q,mean,dist,power,lags,x,hold_back,rescale|garch
UnobservedComponents.forecast,UnobservedComponents.predict|stated||level,trend,irregular,stochastic_level,stochastic_trend,seasonal,freq_seasonal,cycle,autoregressive,exog,use_exact_diffuse|components
EmpiricalCovariance.covariance_,LedoitWolf.covariance_,OAS.covariance_|stated||assume_centered|covariance
EmpiricalCovariance.get_precision,EmpiricalCovariance.precision_,LedoitWolf.get_precision,LedoitWolf.precision_,OAS.get_precision,OAS.precision_|stated||assume_centered|precision
ShrunkCovariance.covariance_|stated||assume_centered,shrinkage|covariance
ShrunkCovariance.get_precision,ShrunkCovariance.precision_|stated||assume_centered,shrinkage|precision
CoxPHFitter.predict_cumulative_hazard,CoxPHFitter.predict_survival_function,FineGrayFitter.predict_cumulative_incidence|stated||#params_|proportional
CoxTimeVaryingFitter.predict_log_partial_hazard|matrix|||identity
CoxTimeVaryingFitter.predict_partial_hazard|matrix|predict_log_partial_hazard||exp
CoxPHFitter.predict_expectation|stated||#params_,#timeline_|proportional
WeibullAFTFitter.predict_survival_function,WeibullAFTFitter.predict_cumulative_hazard,WeibullAFTFitter.predict_percentile,WeibullAFTFitter.predict_median,WeibullAFTFitter.predict_expectation|stated||fit_intercept,#params_|accelerated
ExponentialAFTFitter.predict_survival_function,ExponentialAFTFitter.predict_cumulative_hazard,ExponentialAFTFitter.predict_percentile,ExponentialAFTFitter.predict_median,ExponentialAFTFitter.predict_expectation|stated||fit_intercept,#params_|accelerated
LogNormalAFTFitter.predict_survival_function,LogNormalAFTFitter.predict_cumulative_hazard,LogNormalAFTFitter.predict_percentile,LogNormalAFTFitter.predict_median,LogNormalAFTFitter.predict_expectation|stated||fit_intercept,#params_|accelerated
LogLogisticAFTFitter.predict_survival_function,LogLogisticAFTFitter.predict_cumulative_hazard,LogLogisticAFTFitter.predict_percentile,LogLogisticAFTFitter.predict_median,LogLogisticAFTFitter.predict_expectation|stated||fit_intercept,#params_|accelerated
CSP.transform,SPoC.transform|stated||n_components,transform_into,log,#filters_|filtered
Xdawn.transform|stated||#filters_|filtered
CSP.inverse_transform,SPoC.inverse_transform,DictionaryLearning.inverse_transform,MiniBatchDictionaryLearning.inverse_transform,SparseCoder.inverse_transform,LinearDiscriminantAnalysis.predict_joint_log_proba|matrix|||identity
ArcsinhTransformer.inverse_transform|stated||cofactor|sinh
PowerTransformer.inverse_transform|stated||method,standardize,#anchor_|unpowered
FunctionTransformer.transform,FunctionTransformer.fit_transform|stated||func|named
FunctionTransformer.inverse_transform|stated||inverse_func|named
BayesianRidge.predict_std,ARDRegression.predict_std|stated||#sigma_|spread
DRLearner.effect,DRLearner.ate|stated||featurizer,#categories_,#coef_|effects
SLearner.effect,SLearner.predict,SLearner.ate,TLearner.effect,TLearner.predict,TLearner.ate,XLearner.effect,XLearner.predict,XLearner.ate|stated||#categories_,#models_coef_|effects
MixedLM.predict|stated|||mean
DictionaryLearning.transform,MiniBatchDictionaryLearning.transform,SparseCoder.transform|stated||transform_algorithm,split_sign,#components_|coded
PatchExtractor.transform,PatchExtractor.fit_transform|stated||patch_size,max_patches|patches
GaussianMixture.bic,GaussianMixture.aic|score|score_samples|covariance_type,#means_|criterion
LayerNorm.call|net|X||as_x
Sequential.forward,Sequential.predict,Sequential.predict_proba|net|grad_out,X||as_y
NMF.transform|stated||solver,#components_|factored
LatentDirichletAllocation.transform|stated|||topics
Isomap.transform|stated||n_neighbors,radius,metric,p,#fit_X_|geodesic
LocallyLinearEmbedding.transform|stated||n_neighbors,reg,#fit_X_|barycentre
ComBat.transform|stated||batch_col,categorical_cols,continuous_cols,ref_batch,#batches_|harmonized
"""

#: why a class has no rule, a line a reason: the classes | the mathematics
comptime MEMBER_REASONS: StaticString = """
DecisionTreeClassifier,DecisionTreeRegressor,ExtraTreeClassifier,ExtraTreeRegressor,RandomForestClassifier,RandomForestRegressor,ExtraTreesClassifier,ExtraTreesRegressor,RandomTreesEmbedding,IsolationForest,ImportedTreeModel,RandomSurvivalForest,DARTRegressor,DARTClassifier|a tree's answer is constant between its thresholds: its derivative is 0 almost everywhere and does not exist on them
GradientBoosting,GradientBoostingClassifier,GradientBoostingRegressor,HistGradientBoostingClassifier,HistGradientBoostingRegressor,OrderedRMSE,ExperimentalTwoLevelFeatureFreq,AdaBoostClassifier,AdaBoostRegressor|a sum of trees is constant between their thresholds: its derivative is 0 almost everywhere and does not exist on them
KNeighborsClassifier,KNeighborsRegressor,RadiusNeighborsClassifier,RadiusNeighborsRegressor,NearestNeighbors,KNeighborsTransformer,RadiusNeighborsTransformer,NearestCentroid,LocalOutlierFactor,KNNImputer,IVFIndex,IVFPQIndex,IVFSQIndex,IVFRaBitQIndex,CagraIndex,KDTree,BallTree|which rows are nearest is a discrete search, whose answer jumps where two distances tie
KMeans,MiniBatchKMeans,BisectingKMeans,Birch,DBSCAN,HDBSCAN,AgglomerativeClustering,SpectralClustering,MeanShift,OPTICS,AffinityPropagation,SpectralCoclustering,SpectralBiclustering,SelfOrganizingMap,FlowSOM,Louvain,Leiden,PhenoGraph,PAGA|a cluster's label is an argmin or a search over groups: piecewise constant
Binarizer,KBinsDiscretizer,OrdinalEncoder,OneHotEncoder,TargetEncoder,LabelEncoder,LabelBinarizer,MultiLabelBinarizer,MissingIndicator,HighlyVariableGenes,CategoricalNB,DummyClassifier,DummyRegressor,QuantileTransformer,IsotonicRegression,Pelt|the map is a table of steps, or of line pieces between the fitted data's own quantiles: its derivative changes by jumps at the data
DictionaryLearning,MiniBatchDictionaryLearning,SparseCoder|its transform and its inverse have rules on held atoms; the atoms a fit learns are the end of its own iterations
NMF|its transform with solver='cd' and its inverse have rules; W and H of a fit are not determined by X: W D and D^-1 H give one product for every positive diagonal D, and where the iterations stop is no solution a derivative can be read from
MiniBatchNMF|its inverse has a rule; its transform's multiplicative updates write no exact zero, so which components a row uses is not told, and its fit's W and H are determined by X only up to a scaling
LatentDirichletAllocation|its transform has a rule on held topics; the topics a fit learns are the end of its own iterations from a random start
Isomap,LocallyLinearEmbedding|its transform has a rule: Isomap's by n_neighbors and Euclid's metric; the embedding of a fit is eigenvectors of a graph of nearest rows, with a sign and an order that are choices of the solver
UMAP|a row's place is the end of a fixed number of random attraction and repulsion steps from its nearest fitted rows: no solution of an equation in the row
IPWEstimator,NearestNeighborMatch|the estimate of estimate_ate and estimate_att moves with the outcomes, by the weights and the pairs of the call itself; which rows are kept or matched, and the propensity a fit makes of X, are choices and the end of its iterations
DRLearner,SLearner,TLearner,XLearner|its effect in X has a rule, through its models where they are not linear; an interval is the fit's own estimate and deviation, or its resampled models', which no attribute shows, and does not read X or is not told by it
TSNE,MDS,ClassicalMDS,SpectralEmbedding,DiffusionMap|the embedding is defined for the fitted rows only: there is no map of a new row to differentiate
GaussianProcessClassifier|the class probability is an integral of the logistic function over the latent normal, answered by a fixed series, not by a closed form
TreeExplainer,KernelExplainer,PermutationExplainer|an attribution is a sum of a model's answers over subsets of columns: differentiate the model
ARIMA,AutoARIMA,GARCH,VAR,STL,ETS,ExponentialSmoothing,Theta,AutoTheta,DynamicTheta,OptimizedTheta,DynamicOptimizedTheta,ProphetForecaster,KalmanFilter,ExtendedKalmanFilter,UnscentedKalmanFilter,UnobservedComponents,SimpleKriging,OrdinaryKriging,UniversalKriging,OrdinaryKriging3D,PageRank,KaplanMeierFitter,AalenJohansenFitter|its answer continues or smooths the data it was fitted on, through that fit's own iterations: there is no map of new rows in closed form
GEE,MixedGLM|its mean is the inverse link of a linear predictor, and the link is an object of its family that no number shows: exog @ params, then the link's function, are the nodes to use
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
Harmony,AlternatingLeastSquares,IterativeImputer|its answer is the fixed point of an iteration over all rows together, not a map of each row
ComBat|its transform has a rule without continuous covariates; its fit pools every row's variance and shrinks the sites' effects by iterations
GaussianCopula,StudentTCopula,ClaytonCopula,GumbelCopula,FrankCopula|its densities and its distribution function have rules; a sample is a random draw, and a fit counts orderings
ConstantKernel,WhiteKernel,RBF,Matern,TanimotoKernel,MinMaxKernel,Sum,Product,RationalQuadratic,ExpSineSquared,DotProduct,PairwiseKernel,Exponentiation,CompoundKernel|its matrix K(X, Y), the call of the object itself, has a rule: differentiate that
VariogramModel|its variogram(h) and covariance(h) have rules: differentiate those
WaveletPacket|its signal is an argument of its construction, not of a method: the wavelet functions are the nodes to use
RANSACRegressor|its answer is its own inner estimator's, chosen on a random subset: differentiate that estimator (the node estimator_)
"""


def fn_member_find(name: String) raises -> Int:
    """The rule of the estimator's method `name`, -1 when the table has none. Once per node per session."""
    var row = String("")
    var line = rule_row(MEMBER_RULES, name, row)
    return -1 if line < 0 else FN_RULE_MEMBER_FIRST + line


def _line(name: String) raises -> List[String]:
    """The five columns of a method's line."""
    var row = String("")
    _ = rule_row(MEMBER_RULES, name, row)
    return rule_cut(row, ord("|"))


def fn_member_params(rule: Int) raises -> List[String]:
    """The construction parameters rule `rule` reads (none for a node without one). Once per node per session."""
    var none = List[String]()
    if rule < FN_RULE_MEMBER_FIRST or rule > FN_RULE_MEMBER_LAST:
        return none^
    var rows = rule_cut(String(MEMBER_RULES), ord("\n"))
    var columns = rule_cut(rows[rule - FN_RULE_MEMBER_FIRST], ord("|"))
    if columns[3].byte_length() == 0:
        return none^
    return rule_cut(columns[3], ord(","))


def fn_member_params(rule: Int, keys: List[String], values: List[SchemaValue]) raises -> List[String]:
    """`fn_member_params` of a node whose own named values are `keys` and `values`: "#args" of a copula's line stays only
    where the call hands it parameters that take the place of the object's, which the rule then refuses. Once per node per
    session."""
    var wanted = fn_member_params(rule)
    for k in range(len(keys)):  # small-loop(the node's named values)
        if keys[k] == "args" and len(values[k].numbers) > 0:
            return wanted^
    var kept = List[String](capacity=len(wanted))
    for k in range(len(wanted)):  # small-loop(a rule's parameters: one to four)
        if wanted[k] != "#args":
            kept.append(wanted[k].copy())
    return kept^


def member_rule_word(values: List[SchemaValue]) -> Int:
    """One word that tells two sets of a rule's parameters apart, above the bits an output and its dtype take in a
    binding's signature (autograd/ops_api.mojo `_function_graph`)."""
    var h = UInt64(0xCBF29CE484222325)
    for k in range(len(values)):  # small-loop(a rule's parameters: one or two)
        h = _fnv(h, UInt64(values[k].kind + 1))
        h = _fnv(h, bitcast[DType.uint64](values[k].number))
        var view = values[k].text.as_bytes()
        for i in range(len(view)):  # small-loop(a parameter's word)
            h = _fnv(h, UInt64(view[i]))
        for i in range(len(values[k].numbers)):  # small-loop(a pair of bounds)
            h = _fnv(h, bitcast[DType.uint64](values[k].numbers[i]))
    return Int(h & UInt64(0xFFFFFFFF)) << 20


def member_rule_words(name: String) raises -> String:
    """What the refusal of a backward through an estimator's method adds, nothing for a function (error path only). A
    class's name starts with a capital letter, a function's path does not."""
    var view = name.as_bytes()
    if len(view) == 0 or Int(view[0]) < ord("A") or Int(view[0]) > ord("Z"):
        return String("")
    var net = member_net_words(name)  # lane w914: a layer's method, and a Sequential's
    if net.byte_length() > 0:
        return net^
    if name.startswith("GaussianProcessRegressor."):  # audit w1100b
        # (lane w1106d: the mean through the fit, autograd/member_rules_process.mojo)
        return String(". The rule of its predict serves X, and, for a process fitted by fit(X, y) on tensors that require "
                      + "a gradient, the training rows and targets too: through the dual coefficients and, by the implicit "
                      + "function theorem where the log marginal likelihood's gradient is 0, through the kernel's fitted "
                      + "numbers, for a kernel made of RBF, RationalQuadratic, DotProduct, ConstantKernel and WhiteKernel "
                      + "by sums and products. Another kernel's second derivatives in its numbers are not stated (Matern, "
                      + "ExpSineSquared, a power, a pairwise kernel): fit it on detached tensors. The deviation and the "
                      + "covariance predict answers beside the mean have no rule")
    var series = member_series_words(name)  # lane w1106d: a forecaster's methods, with a rule or without
    if series.byte_length() > 0:
        return series^
    if fn_member_find(name) >= 0:
        return String(". Its rule serves the gradient with respect to a matrix X, for the settings whose map it states. "
                      + "Through the fit itself the rules are StandardScaler.transform, PCA.transform, Ridge.predict and "
                      + "LinearRegression.predict, fitted by fit(X) or fit(X, y), and, by the implicit function theorem at "
                      + "the fitted coefficients, the predictions, coef_ and intercept_ of LogisticRegression (any count of "
                      + "classes, an L1 share with two alone, not solver='liblinear'), PoissonRegressor, GammaRegressor, "
                      + "TweedieRegressor, Ridge, "
                      + "LinearRegression, Lasso and ElasticNet with one target, fitted by fit(X, y) or "
                      + "fit(X, y, sample_weight), and KernelRidge.predict with a linear, rbf, poly or sigmoid kernel, "
                      + "fitted by fit(X, y), and SVC.decision_function (two classes) and SVR.predict with those kernels, "
                      + "gamma a number or 'auto', fitted by fit(X, y): fit any other on detached tensors. Of settings "
                      + "given as tensors it serves a kernel's theta (clone_with_theta), an unfitted VariogramModel's "
                      + "psill, range and nugget, and through those fits the penalty's C or alpha: detach any other")
    var dot = name.find(".")
    var row = String("")
    if rule_row(MEMBER_REASONS, String(name[byte=:dot]) if dot > 0 else name.copy(), row) >= 0:
        var parts = rule_cut(row, ord("|"))
        return String(". It runs forward only: ") + parts[1]
    return String(". An estimator's method has a rule where its fitted map has a derivative in closed form; most fits' own "
                  + "answers (fit_transform), a predicted class and a method of several arrays have none")


def fn_member_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of an estimator's method into `r`; False: no rule for this call (module note). The call's named
    values are the state's construction parameters (autograd/ops_api.mojo `_member_graph`)."""
    var columns = _line(call.name)
    if columns[1] == "stated":  # lane w1106: the method's own formula (autograd/member_rules_stated.mojo)
        return member_stated_rule(call, r, columns[4], call.array("@state"), call.whole("@fit", 0))
    if columns[1] != "score" and columns[1] != "distance":
        return _method_rule(call, r, columns)
    # lane w1106: a score, the rule of the method it is made of after its own derivative (autograd/member_rules_score.mojo)
    var x = member_score_x(call)
    var state = call.array("@state")
    if x < 0 or state < 0 or call.output != 0 or call.in_ids[x] or call.complex or call.in_shapes[x].ndim != 2:
        return False
    if call.named("@fit"):  # (a score through the fit: the predictions' own node, then metrics.r2_score, has that rule)
        return member_setting_refuse(call, r)
    if columns[1] == "distance":
        return member_distance_rule(call, r, x, state)
    var inner = member_score_inner(call, columns[2], columns[4], x, state)
    if inner.out_shape.ndim == 0:
        return False
    var needs: List[Bool] = [False, True]
    var build = RuleBuild(inner, needs)
    if not _method_rule(inner, build, _line(inner.name)):
        return False
    build.finish()
    return member_score_programs(call, r, columns[2], columns[4], x, state, inner, build)


def _method_rule(call: RuleCall, mut r: RuleBuild, columns: List[String]) raises -> Bool:
    """The programs of a method by its line's form (every one but a score)."""
    if columns[1] == "net":  # (lane w914, a layer: its input has any number of axes and any argument name)
        return member_net_rule(call, r, columns)
    var x = call.array("X")
    var state = call.array("@state")
    if columns[1] == "fit":
        # lane w1100: a FITTED ATTRIBUTE (coef_, intercept_) has no X: it is differentiable only through its state's fit,
        # in the tensors the state was fitted on (autograd/rules_implicit_fit.mojo)
        if state < 0 or call.output != 0 or call.complex or not call.named("@fit"):
            return False
        # (settings given as tensors: a fit's rule may read one, the penalty's strength, where the state was fitted
        # since: "@fit" above MEMBER_FIT_SETTINGS, audit w1100a; any other is refused by its name, audit w1097a)
        if call.whole("@fit", 0) <= MEMBER_FIT_SETTINGS and member_setting_refuse(call, r):
            return True
        if member_fit_rule(call, r, -1, state):
            return True
        return member_setting_refuse(call, r)
    if x < 0 or state < 0 or call.output != 0 or call.in_ids[x]:
        return False
    if columns[1] == "object":  # (a kernel object: X, Y and theta; lane w1097: a compound's answer has three axes)
        if call.name.endswith(".diag"):  # (each row with itself: audit w1097a)
            return member_diagonal_rule(call, r, x)
        return member_object_rule(call, r, x, state)
    if columns[1] == "variogram":  # lane w1097 (h of any shape, and the settings that are tensors)
        return member_variogram_rule(call, r, x, state)
    var plain = (call.in_shapes[x].ndim == 2 and call.out_shape.ndim >= 1 and call.out_shape.ndim <= 2
                 and not call.complex)
    if call.named("@fit"):  # (inputs more: the state was fitted on tensors that require a gradient)
        # (or made with settings that do: named in the refusal, audit w1097a; but for the one a fit's rule reads, the
        # penalty's strength of a state fitted since: "@fit" above MEMBER_FIT_SETTINGS, audit w1100a)
        if call.whole("@fit", 0) <= MEMBER_FIT_SETTINGS and member_setting_refuse(call, r):
            return True
        if plain and member_fit_rule(call, r, x, state):
            return True
        return member_setting_refuse(call, r)
    if columns[1] == "sphere":  # (grids and coefficients: more axes, and complex numbers as pairs)
        return member_sphere_rule(call, r, x)
    if not plain:
        return False
    if len(call.in_shapes) != 2:  # (a second array: only a map that adds what does not depend on X, and X's part alone)
        for i in range(len(call.in_shapes)):  # small-loop(the call's inputs)
            if i != x and r.wants(i):
                return False
        if columns[1] != "same":
            return False
    if columns[1] == "scaled":  # (a scaler fitted on the rows it scales: audit w1097a)
        return served_scale(call, r, x, columns[4], False)
    if (columns[1] != "linear" and columns[1] != "over" and columns[1] != "times" and columns[1] != "project"
            and columns[1] != "expand"):
        return member_map_rule(call, r, columns, x, state)
    var n = call.in_shapes[x].d[0]
    var d = call.in_shapes[x].d[1]
    if columns[1] == "linear":
        return _linear(call, r, x, state, columns[2], columns[4], n, d)
    if call.out_shape.ndim != 2:
        return False
    var c = call.out_shape.d[1]
    if columns[1] == "over" or columns[1] == "times":
        return _scale(call, r, x, state, columns[1] == "over", columns[2], d)
    var project = columns[1] == "project"
    var whiten = call.truth("whiten", False)
    var rows = c if project else d
    var kept = _keep(r, call, state, columns[2], [rows, d if project else c])
    var spread = -1
    if whiten:
        var variance = _read(r.forward, call, state, "explained_variance_", [rows])
        var root = r.forward.sqrt(variance)
        spread = member_kept(r, root)
        # PCA leaves a component whose singular value is below 1e-10 unscaled, both ways (core/classical_host_predict.mojo
        # HOST_WHITEN_SKIP_ZERO): its factor is not the root of its variance there. IncrementalPCA divides by 0, and its
        # inverse multiplies by it, which is right. A fact of the state alone: decided here, not at each call
        if call.name != "IncrementalPCA.inverse_transform" and not member_over(call):
            member_refuse(r, String("a component whose variance is 0 is not whitened"))
    var g = r.gradient()
    if project:
        if spread >= 0:
            g = r.backward.div(g, spread)
        var pulled = r.backward.matmul(g, kept)
        r.give(x, pulled)
        return True
    var turned = r.backward.transpose(kept)
    var back = r.backward.matmul(g, turned)
    if spread >= 0:
        back = r.backward.mul(back, spread)
    r.give(x, back)
    return True


def _scale(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, over: Bool, attribute: String, d: Int) raises -> Bool:
    """A scaler, one factor a column, and its clip: a clipped answer lies on a bound, where the answer is constant."""
    var divides = call.truth("with_std", True) and call.truth("with_scaling", True)
    var low = Float32(-1)
    var high = Float32(1)
    var floored = True
    var clips = call.truth("clip", False)
    var bounds = call.at("feature_range")
    if bounds >= 0:
        if len(call.values[bounds].numbers) != 2:
            return False
        low = Float32(call.values[bounds].numbers[0])
        high = Float32(call.values[bounds].numbers[1])
    if call.at("max_value") >= 0:
        clips = True
        high = Float32(call.real("max_value", 0.0))
        low = -high
        floored = call.truth("zero_center", True)  # (Scanpy's: an uncentred answer is clipped above only)
    var factor = -1
    if divides:
        factor = _keep(r, call, state, attribute, [d])
    var y = -1
    if clips:
        y = r.keep_answer()
    var g = r.gradient()
    if factor >= 0:
        g = r.backward.div(g, factor) if over else r.backward.mul(g, factor)
    if clips:
        var most = r.backward.number(y, high)
        var free = r.backward.compare(RULE_LT, y, most)
        if floored:
            var least = r.backward.number(y, low)
            var above = r.backward.compare(RULE_GT, y, least)
            free = r.backward.mul(above, free)
        g = r.backward.mul(g, free)
    r.give(x, g)
    return True


def _linear(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, attribute: String, link: String, n: Int,
            d: Int) raises -> Bool:
    """A linear model's answer through its link (the link's own part is autograd/member_rule_kit.mojo `member_link_of`
    and `member_link_pull`, which the rule through the model's fit reads too: lane w1100, one body)."""
    var form = member_link_of(call, link)
    if not form.served:
        return False
    var targets = form.targets
    var weights = _keep(r, call, state, attribute, [targets, d])
    var y = -1
    if form.reads_answer():
        y = r.keep_answer()
    var g = r.gradient()
    var dz = member_link_pull(r.backward, call, form, g, y)
    var rows = r.backward.reshape(dz, [n, targets])
    var pulled = r.backward.matmul(rows, weights)
    r.give(x, pulled)
    return True
