# scikit-learn's module layout in Mojolearn

`from sklearn.<module> import <Name>` becomes `from mojolearn.<module> import <Name>`.
The public submodules each estimator is importable from are schema data,
`src/core/schema/layout/public_modules.json`; `tools/ops/gen_member_schema.py` carries them into
the manifest's `"modules"` and `tools/ops/gen_adapters.py` into the Python adapter, which
registers every submodule at import. Among them are the scikit-learn modules below:

```python
from mojolearn.calibration import CalibratedClassifierCV
from mojolearn.covariance import EllipticEnvelope, MinCovDet
from mojolearn.cross_decomposition import CCA, PLSCanonical, PLSRegression
from mojolearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from mojolearn.feature_selection import RFE, SelectKBest, VarianceThreshold
from mojolearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from mojolearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, Product, Sum, WhiteKernel
from mojolearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from mojolearn.isotonic import IsotonicRegression
from mojolearn.kernel_approximation import Nystroem, RBFSampler
from mojolearn.kernel_ridge import KernelRidge
from mojolearn.multiclass import OneVsRestClassifier
from mojolearn.multioutput import MultiOutputClassifier, MultiOutputRegressor
from mojolearn.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB
from mojolearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from mojolearn.semi_supervised import LabelPropagation, LabelSpreading
```
