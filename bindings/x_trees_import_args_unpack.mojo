# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The argument words of the imported-tree-model entries of both x_trees
bindings (`x_trees_import_load`, `x_trees_import_predict`; lane
gbdt-import-1): read once per call from the door's Python words into typed
values, so the GPU binding and the host binding admit the same words."""
from std.python import PythonObject


struct ImportPredictArgs(Movable):
    var n: Int
    var d: Int
    var kind: Int
    var t0: Int
    var t1: Int
    var missing_set: Bool
    var missing: Float32

    def __init__(out self, params: PythonObject, missing: PythonObject) raises:
        """params = [n, d, kind, t0, t1, missing_set]; missing a float."""
        if len(params) != 6:
            raise Error("x_trees_import_predict: params must hold 6 values")
        self.n = Int(py=params[0])
        self.d = Int(py=params[1])
        self.kind = Int(py=params[2])
        self.t0 = Int(py=params[3])
        self.t1 = Int(py=params[4])
        self.missing_set = Int(py=params[5]) != 0
        self.missing = Float32(Float64(py=missing))
        if self.n < 0 or self.d < 1:
            raise Error("x_trees_import_predict: needs n >= 0 rows and d >= 1 columns")


def import_load_args(source: PythonObject, is_path: PythonObject, format: PythonObject) raises -> Tuple[String, Bool, Int]:
    """(the text or the path, whether it is a path, the format code)."""
    return (String(py=source), Int(py=is_path) != 0, Int(py=format))
