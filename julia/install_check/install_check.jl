# SPDX-License-Identifier: Apache-2.0
#
# The Julia install check (tools/ops/install_checks.sh): run in a fresh project environment into which the package was
# added (`Pkg.develop(path = ...)`, as julia/Mojolearn.jl/README.md says: the release registers no package yet), over
# the release's core library (MOJOLEARN_LIB_DIR). One small fit and predict over the real library, the same fit in
# every language's install check: KMeans with 2 clusters and seed 0 over the 6 rows below. It prints what the library
# says it is (runtime_report: its version, vendor and schema hash), the column it runs on and the predicted rows; exit
# 1 on an error or when the prediction is not one label per row.
using Mojolearn

function main()
    X = Float32[0 0; 0 1; 1 0; 10 10; 10 11; 11 10]   # 6 rows, 2 features
    model = KMeans(n_clusters = 2, random_state = 0)
    fit!(model, X)
    labels = predict(model, X)
    println("INSTALL_CHECK report ", Mojolearn.runtime_report())
    println("INSTALL_CHECK column ", mojolearn_column())
    println("INSTALL_CHECK rows ", length(labels))
    close(model)
    return length(labels) == 6 ? 0 : 1
end

code = try
    main()
catch e
    println("INSTALL_CHECK error: ", sprint(showerror, e))
    1
end
exit(code)
