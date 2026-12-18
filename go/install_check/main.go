// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// The Go install check (tools/ops/install_checks.sh): built in a fresh module that requires
// github.com/mojolearn/mojolearn/go/mojolearn at the release's version, fetched the way `go get` fetches it (from a
// module proxy directory made of the commit's go/mojolearn: no replace) and linked, with no variable set, with the
// release's core library from its native archive in /opt/mojolearn (go/mojolearn/runtime_library.go). One small fit
// and predict over the real library, the same fit in every language's install check: KMeans with 2 clusters and seed
// 0 over the 6 rows below. It prints what the library says it is (runtime_report: its version, vendor and schema
// hash), the column it runs on and the predicted rows; exit 1 on an error or when the prediction is not one label
// per row.
package main

import (
	"fmt"
	"os"
	"strings"

	"github.com/mojolearn/mojolearn/go/mojolearn"
)

func main() {
	x := mojolearn.NewMatrix[float32](6, 2)
	copy(x.Data, []float32{0, 0, 0, 1, 1, 0, 10, 10, 10, 11, 11, 10})
	km, err := mojolearn.NewKMeans(mojolearn.KMeansParams{NClusters: mojolearn.Some(2), RandomState: mojolearn.Some(mojolearn.Int(0))})
	if err != nil {
		fail(err)
	}
	if err := km.Fit(x); err != nil {
		fail(err)
	}
	labels, err := km.Predict(x)
	if err != nil {
		fail(err)
	}
	report, err := mojolearn.RuntimeReport()
	if err != nil {
		fail(err)
	}
	value, _ := report.Get("value")
	column, err := mojolearn.Column()
	if err != nil {
		fail(err)
	}
	// the core answers a JSON output as ONE TEXT value (a TextValue of rank 0); its bytes or its texts are read as the
	// same text, so the report line is the JSON document itself, never Go's rendering of a container
	var text string
	switch v := value.Array.(type) {
	case mojolearn.TextValue:
		text = string(v)
	case mojolearn.Labels:
		text = strings.Join(v, "")
	case *mojolearn.Matrix[uint8]:
		text = strings.TrimRight(string(v.Data), "\x00")
	default:
		fail(fmt.Errorf("runtime_report's value is a %T, not its JSON text", value.Array))
	}
	fmt.Printf("INSTALL_CHECK report %s\n", text)
	fmt.Printf("INSTALL_CHECK column %+v\n", column)
	fmt.Printf("INSTALL_CHECK rows %d\n", labels.Rows)
	if err := km.Release(); err != nil {
		fail(err)
	}
	if labels.Rows != 6 || len(labels.Data) != 6 {
		os.Exit(1)
	}
}

func fail(err error) {
	fmt.Println("INSTALL_CHECK error:", err)
	os.Exit(1)
}
