// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// Find three clusters with k-means and check their centers.
package main

import (
	"fmt"
	"log"
	"math"
	"sort"

	"github.com/mojolearn/mojolearn/go/mojolearn"
)

func must[T any](v T, err error) T {
	if err != nil {
		log.Fatal(err)
	}
	return v
}

func main() {
	// nine points around each of three centers
	truth := [][]float32{{0, 0}, {5, 5}, {10, 0}}
	x := mojolearn.NewMatrix[float32](27, 2)
	for i := 0; i < 27; i++ {
		center := truth[i/9]
		copy(x.Row(i), []float32{center[0] + 0.1*float32(i%9/3-1), center[1] + 0.1*float32(i%3-1)})
	}

	model := must(mojolearn.NewKMeans(mojolearn.KMeansParams{NClusters: mojolearn.Some(3),
		NInit: mojolearn.Some(mojolearn.Int(5)), RandomState: mojolearn.Some(mojolearn.Int(7))}))
	defer model.Release()
	if err := model.Fit(x); err != nil {
		log.Fatal(err)
	}
	labels := must(model.Predict(x)).Data
	fitted := must(model.ClusterCenters())
	centers := [][]float32{fitted.Row(0), fitted.Row(1), fitted.Row(2)}
	sort.Slice(centers, func(a, b int) bool { return centers[a][0] < centers[b][0] })

	fmt.Println("centers", centers, "digest", must(model.IdentityDigest()))
	for k, want := range truth {
		if math.Abs(float64(centers[k][0]-want[0])) >= 0.01 || math.Abs(float64(centers[k][1]-want[1])) >= 0.01 {
			log.Fatal("a center is off")
		}
	}
	for i, label := range labels {
		if label != labels[i/9*9] {
			log.Fatal("a group was split")
		}
	}
}
