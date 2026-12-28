# Provenance of the tree explainers and the imported tree models

What lane w1060 took from reference libraries, for behaviour only (names, parameters, shapes, refusal words, the order of
a sum). No source text of another library was copied, and no Modular source was read (`docs/MODULAR_LICENSE_REVIEW.md`;
`AGENTS.md`, "Modular MAX licensing").

| What | File | Source |
| --- | --- | --- |
| `ImportedTreeModel.predict`: the shapes of `strict_shape`, `approx_contribs`, `training`, which ranges the contributions take, the refusal words | `import_member.mojo` | XGBoost 3.4.1 (Apache-2.0), the documentation of `Booster.predict` in `core.py` and the message texts of its library |
| The registered objectives, the linear booster, targets and vector leaves | `tree_import.mojo` | XGBoost 3.4.1 (Apache-2.0), its documented model schema and the names its library holds; shap 0.54.1 (MIT), `XGBTreeModelLoader`, for the fields a tree has |
| Saabas' approximation | `shap_imported.mojo` | A. Saabas, "Interpreting random forests" (2014); shap 0.54.1 (MIT), the definition `shap_values(approximate=True)` documents |
