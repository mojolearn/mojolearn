// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// Test whether samples differ: Welch's t test, the Mann-Whitney U test and an analysis of variance.
package main

import (
	"fmt"
	"log"
	"math"

	"github.com/mojolearn/mojolearn/go/mojolearn"
)

func must[T any](v T, err error) T {
	if err != nil {
		log.Fatal(err)
	}
	return v
}

// number is the number an answer holds under name.
func number(answer mojolearn.Outputs, name string) float64 {
	output, ok := answer.Get(name)
	if !ok {
		log.Fatal("no output ", name)
	}
	switch a := output.Array.(type) {
	case *mojolearn.Matrix[float64]:
		return a.Data[0]
	case *mojolearn.Tensor[float64]:
		return a.Data[0]
	}
	return output.Scalar
}

func main() {
	treated := mojolearn.Vector([]float64{8, 9, 10, 11, 12})
	control := mojolearn.Vector([]float64{1, 2, 3, 4, 5})

	welch := must(mojolearn.StatsTtestInd(treated, control, mojolearn.StatsTtestIndEqualVar(mojolearn.Bool(false))))
	ranks := must(mojolearn.StatsMannwhitneyu(treated, control))
	groups := must(mojolearn.StatsFOneway([]mojolearn.Array{
		mojolearn.Vector([]float64{1, 2, 3}), mojolearn.Vector([]float64{4, 5, 6})}))

	t, u, f := number(welch, "statistic"), number(ranks, "statistic"), number(groups, "statistic")
	fmt.Println("Welch t", t, "p", number(welch, "pvalue"), "Mann-Whitney U", u, "p", number(ranks, "pvalue"), "F", f)
	// by hand: the means differ by 7 and the error of that is 1; all 25 pairs favour the treated; F is 13.5
	if math.Abs(t-7) >= 1e-4 || number(welch, "pvalue") >= 0.001 {
		log.Fatal("the t test is off")
	}
	if math.Abs(u-25) >= 1e-9 || number(ranks, "pvalue") >= 0.01 {
		log.Fatal("the rank test is off")
	}
	if math.Abs(f-13.5) >= 1e-4 {
		log.Fatal("the analysis of variance is off")
	}
}
