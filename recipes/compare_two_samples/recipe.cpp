// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
// Test whether samples differ: Welch's t test, the Mann-Whitney U test and an analysis of variance.
#include <mojolearn/functions.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(bool holds, const char *what) { if (!holds) throw std::runtime_error(what); }

// the number an answer holds under `name`
static double number(const mojolearn::Outputs &answer, const char *name) {
    const mojolearn::AnyArray &array = answer.array(name);
    return array.size() == 1 ? array.data<double>()[0] : answer.scalar(name);
}

int main() try {
    const std::vector<double> treated = {8, 9, 10, 11, 12}, control = {1, 2, 3, 4, 5};
    const std::vector<double> one = {1, 2, 3}, two = {4, 5, 6};

    mojolearn::stats::ttest_ind_params unequal;
    unequal.equal_var = false;
    const auto welch = mojolearn::stats::ttest_ind(treated, control, unequal);
    const auto ranks = mojolearn::stats::mannwhitneyu(treated, control);
    const auto groups = mojolearn::stats::f_oneway({one, two});

    const double t = number(welch, "statistic"), u = number(ranks, "statistic"), f = number(groups, "statistic");
    std::cout << "Welch t " << t << " p " << number(welch, "pvalue") << " Mann-Whitney U " << u << " p "
              << number(ranks, "pvalue") << " F " << f << "\n";
    // by hand: the means differ by 7 and the error of that is 1; all 25 pairs favour the treated; F is 13.5
    check(std::fabs(t - 7) < 1e-4 && number(welch, "pvalue") < 0.001, "the t test is off");
    check(std::fabs(u - 25) < 1e-9 && number(ranks, "pvalue") < 0.01, "the rank test is off");
    check(std::fabs(f - 13.5) < 1e-4, "the analysis of variance is off");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
