# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLASSES OF THE FOREST MEMBER'S MODEL FILES, one list for every reader (lane w732): the file bodies
(core/archive_member_entry.mojo, xtrees/archive_unit_trees.mojo), the ONNX writer (core/onnx_ml_export.mojo), the fit's
forget point (core/member_schema_state.mojo) and verify's round trip (core/verify_run.mojo) each held their own copy.
Pure functions of a name, asked once per save, load, construction or round trip. No state, no Python."""


def single_tree_class(name: String) -> Bool:
    """A class of one tree (family TREE): DecisionTree* and ExtraTree*, scikit-learn's DecisionTree* with
    splitter='random' and its own max_features default."""
    return (name == "DecisionTreeClassifier" or name == "DecisionTreeRegressor" or name == "ExtraTreeClassifier"
            or name == "ExtraTreeRegressor")


def randomforest_file_class(name: String) -> Bool:
    """A class whose model file is `mojolearn-randomforest-1`: RandomForest* and the single trees (either splitter)."""
    return name == "RandomForestClassifier" or name == "RandomForestRegressor" or single_tree_class(name)


def extratrees_file_class(name: String) -> Bool:
    """A class whose model file is `mojolearn-extratrees-1`: the ExtraTrees* forests."""
    return name == "ExtraTreesClassifier" or name == "ExtraTreesRegressor"


def forest_file_class(name: String) -> Bool:
    """A class whose model file is one of the forest member's two."""
    return randomforest_file_class(name) or extratrees_file_class(name)
