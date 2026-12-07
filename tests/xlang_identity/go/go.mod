// The Go runner of the cross-language identity cases: a program over the repository's Go adapter (go/mojolearn),
// replaced by its directory, so nothing is fetched. Build with go/mojolearn/mojolearn_env.sh's CGO_* variables
// (tools/ops/xlang_identity.py sets them).
module mojolearn.org/xlang_identity

go 1.21

require mojolearn.org/go/mojolearn v0.0.0

replace mojolearn.org/go/mojolearn => ../../../go/mojolearn
