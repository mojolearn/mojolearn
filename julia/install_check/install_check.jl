# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# The Julia install check (tools/ops/install_checks.sh, the julia unit): run in a clean depot and project environment
# into which the package was added as General installs it (`Pkg.add`, with its Artifacts.toml naming the release's
# native archives), with no MOJOLEARN_* variable set: the library is the artifact Pkg installed. One small fit and
# predict over the real library, the same fit in every language's install check: KMeans with 2 clusters and seed 0
# over the 6 rows below. It prints the directory the library was loaded from, what the library says it is
# (runtime_report: its version, vendor and schema hash), the column it runs on and the predicted rows; exit 1 on an
# error or when the prediction is not one label per row.
using Mojolearn

function main()
    X = Float32[0 0; 0 1; 1 0; 10 10; 10 11; 11 10]   # 6 rows, 2 features
    model = KMeans(n_clusters = 2, random_state = 0)
    fit!(model, X)
    labels = predict(model, X)
    # the core answers a JSON output as ONE TEXT value; texts or bytes are read as the same text, so the report line is
    # the JSON document itself, never Julia's rendering of a vector (its escaped quotes hide the version)
    report = Mojolearn.runtime_report()
    text = report isa AbstractString ? String(report) :
           report isa AbstractVector{<:AbstractString} ? join(report) :
           report isa AbstractArray{UInt8} ? rstrip(String(copy(vec(report))), '\0') :
           error("runtime_report's value is a $(typeof(report)), not its JSON text")
    println("INSTALL_CHECK library ", Mojolearn._LIB_DIR[])
    println("INSTALL_CHECK report ", text)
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
