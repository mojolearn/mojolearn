# Provenance of the tree explainers and the imported tree models

What lane w1060 took from reference libraries, for behaviour only (names, parameters, shapes, refusal words, the order of
a sum). No source text of another library was copied, and no Modular source was read (`docs/MODULAR_LICENSE_REVIEW.md`;
`AGENTS.md`, "Modular MAX licensing").

| What | File | Source |
| --- | --- | --- |
| `ImportedTreeModel.predict`: the shapes of `strict_shape`, `approx_contribs`, `training`, which ranges the contributions take, the refusal words | `import_member.mojo` | XGBoost 3.4.1 (Apache-2.0), the documentation of `Booster.predict` in `core.py` and the message texts of its library |
| The registered objectives, the linear booster, targets and vector leaves | `tree_import.mojo` | XGBoost 3.4.1 (Apache-2.0), its documented model schema and the names its library holds; shap 0.54.1 (MIT), `XGBTreeModelLoader`, for the fields a tree has. A model file XGBoost 3.4.1 wrote, for the vector leaves; its own test `xgboost/testing/updater.py`, for the order of a row's quantiles; a run of it, for the interaction values of a linear booster (it raises) and for several expectiles (the steps between a row's columns, and the margins of its saved `base_score`, read off the numbers it printed) |
| `TreeExplainer`'s interventional values | `shap_imported.mojo` | S. Lundberg et al., "From local explanations to global understanding with explainable AI for trees", Nature Machine Intelligence 2 (2020), the definition and the Shapley weights; written from the definition (shap's own body is a compiled extension that was not read) |
| `model_output`, which model takes which, `tree_limit`, `y`, the refusal words | `explain_member.mojo` | shap 0.54.1 (MIT), `shap/explainers/_tree.py` |
| `KernelExplainer`'s `l1_reg` | `agnostic_l1.mojo`, `explain_member.mojo` | shap 0.54.1 (MIT), `shap/explainers/_kernel.py` `KernelExplainer.solve` (the doubled rows, the words); B. Efron et al., "Least angle regression", Annals of Statistics 32 (2004); J. H. Goodnight, "A tutorial on the SWEEP operator", The American Statistician 33 (1979), the linear algebra; scikit-learn 1.9.1 (BSD-3-Clause), `_least_angle.py` (the path's tolerances, `LassoLarsIC`'s criterion and its refusal). A tie takes the lowest feature index; an active coefficient of the plain path that crosses zero stays active |
| CatBoost's answers by loss, and why no JSON file has text or embedding features | `tree_import.mojo`, `catboost_features.mojo` | CatBoost (Apache-2.0), `CatBoostRegressor.predict`'s documentation and `core.py` `_get_default_prediction_type`, `eval_helpers.cpp` `PrepareEval`, `model_exporter.cpp` `ExportModel` ("Can save model with text features only in cbm format") |
| The interaction values of a split on several categorical columns | `shap_imported.mojo` | derived here from CatBoost's rule for SHAP values, equal shares among a combination's columns, applied to both sides of a pair |
| Saabas' approximation | `shap_imported.mojo` | A. Saabas, "Interpreting random forests" (2014); shap 0.54.1 (MIT), the definition `shap_values(approximate=True)` documents |
