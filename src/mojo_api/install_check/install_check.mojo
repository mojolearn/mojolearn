# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# The Mojo install check (tools/ops/install_checks.sh): this program built outside the checkout against the Mojo API's
# precompiled package in the release's native archive (`-I <archive>/lib/mojo`, mojo_api.mojoc; src/mojo_api/LINKING.md
# "Without a checkout") and linked with the release's core library (the -L, -l and -rpath of LINKING.md, the library
# lib/mojolearn_select chooses). One small fit and predict over the real library, the same fit in every
# language's install check: KMeans with 2 clusters and seed 0 over the 6 rows below. It prints what the library says it
# is (runtime_report: its version, vendor and schema hash; and the linked library's schema hash), the column it runs on
# and the predicted rows; exit 1 on an error or when the prediction is not one label per row.
from std.sys import exit
from mojo_api.capi_extern import mojolearn_core_schema_hash
from mojo_api.capi_pack import core_column
from mojo_api.estimators_generated import KMeans
from mojo_api.functions import FunctionArray, function_call, function_id
from mojo_api.functions_generated import FN_RUNTIME_REPORT
from mojo_api.values import SchemaValue


def run() raises -> Int:
    var x: List[Float32] = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 10.0, 10.0, 10.0, 11.0, 11.0, 10.0]
    var model = KMeans(n_clusters=2, random_state=0)
    model.fit(x, 6, 2)
    var labels = model.predict(x, 6, 2)
    var no_arrays = List[FunctionArray]()  # (function_call borrows its arrays `mut`: a named list)
    var report = function_call(function_id(FN_RUNTIME_REPORT), List[String](), List[SchemaValue](), List[String](),
                               no_arrays)
    var parts = report.text("value")
    var text = String("")
    for k in range(len(parts)):  # small-loop(the one text value's parts)
        text += parts[k]
    var column = core_column()
    print("INSTALL_CHECK report " + text + " linked_schema_hash=" + String(mojolearn_core_schema_hash()))
    print("INSTALL_CHECK column device=" + String(column[0]) + " vendor=" + String(column[1]) + " mode="
          + String(column[2]))
    print("INSTALL_CHECK rows " + String(len(labels)))
    return 0 if len(labels) == 6 else 1


def main() raises:
    var code = 1
    try:
        code = run()
    except error:
        print("INSTALL_CHECK error: " + String(error))
    exit(code)
