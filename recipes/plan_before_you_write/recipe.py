# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Judge a plan of several operations before writing it, and repair it by what the report says."""
import json

import mojolearn as ml


def judge(steps):
    """The report on `steps` over 200 rows of 8 features and their labels."""
    plan = {"inputs": {"X": {"shape": [200, 8]}, "y": {"shape": [200]}}, "steps": steps}
    return json.loads(ml.catalog.validate(json.dumps(plan)))


fitted = [
    {"name": "scaled", "operation": "preprocessing.StandardScaler.fit_transform", "arrays": {"X": "X"}},
    {"name": "model", "operation": "linear_model.Ridge.fit", "arrays": {"X": "scaled", "y": "y"}},
]
# a pipeline's steps before the last have to transform: a ridge regression does not
wrong = judge(fitted + [{"name": "next", "operation": "linear_model.Ridge.transform", "object": "model", "arrays": {"X": "scaled"}}])
problem = wrong["problems"][0]
print(problem["error"], "|", problem["message"], "| it has", ", ".join(problem["alternatives"]))

repaired = judge(fitted + [{"name": "next", "operation": "linear_model.Ridge.predict", "object": "model", "arrays": {"X": "scaled"}}])
print("repaired:", repaired["valid"], repaired["steps"][-1]["outputs"])

assert not wrong["valid"] and problem["error"] == "UNSUPPORTED_OPERATION" and "predict" in problem["alternatives"]
assert repaired["valid"] and repaired["steps"][-1]["outputs"][0]["shape"][0] == 200
