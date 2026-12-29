# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The held-out curves CatBoost 1.2.10 printed and the iteration each of its detectors stopped at, for
overfitting_detector_curves.mojo (the host detector) and overfitting_detector_curves_device.mojo (its device twin).

Q15 of w1089/probes2.txt: three fits of 40 rounds under RMSE, no best-model cut, so the tree count is the round a detector
stopped in (40: never). Three rows are worked by hand here. The first curve's steps, times 1e4: 31, 179, 14, 19, -13, 14, 10,
66, 11, 5, 8, 7. Four steps up give W = 10, z = 5 / 2.7386 = 1.826, p = 0.068: below 0.1, and od_pval 0.1 stops at tree 5.
The fifth is down and the smallest: W = 14, p = 0.080; with the sixth W = 20, z = 9.5 / 4.7697, p = 0.046: od_pval 0.05 stops
at tree 7. IncToDec at od_wait 8 and od_pval 1e-6: the expected gain is 0.99 times the fifth step's 0.0012757, and after the
eleventh tree 0.0012011 over the 0.0335215 lost is 0.03583, p = exp(-0.5 / 0.03583) = 8.7e-7: tree 11. Read from the mean
squared errors the same rule gives 1.2e-6 there and stops at tree 12, so the detector reads the root."""
from checks.native_tests.testsuite_cases import require
from gbdt.overfitting_detector.overfitting_detector import (
    OD_INC_TO_DEC, OD_WILCOXON, OverfittingDetector, make_overfitting_detector, od_type_for_loss,
)

comptime OD_CURVES = 3
#: a curve's cases: two detectors, three waits, five thresholds
comptime OD_CASES = 30


def od_curve(which: Int) -> List[Float64]:
    if which == 0:
        return [
            0.2932911747129636, 0.2963749279991038, 0.3142594808539569, 0.31568079143011724, 0.31753298738090663,
            0.3162572630713375, 0.3176515588093312, 0.3186409221868422, 0.32525210322950104, 0.32635287054748174,
            0.32681270880878155, 0.3275799937354908, 0.32832928162623315, 0.32691947875542393, 0.3277518804503706,
            0.3231087728410067, 0.323121433865162, 0.3230732855371187, 0.3212507978270007, 0.3213773676159992,
            0.3217102440727795, 0.3171997794644208, 0.31859167455287296, 0.3191267119711524, 0.3176768806431248,
            0.3175654196704379, 0.31586468906551446, 0.3165803942104666, 0.31775377225476786, 0.31791668684117547,
            0.31869970596723624, 0.31824544315757197, 0.31909458085962233, 0.3189859675162761, 0.3184455584803187,
            0.31757461145613475, 0.3184948823423568, 0.3182299009161875, 0.3182343720588884, 0.31825692251644394,
        ]
    if which == 1:
        return [
            0.2717764050646709, 0.26479161897705883, 0.26194398016306797, 0.26245213997848654, 0.2571318660079566,
            0.25771725518533894, 0.256750545509239, 0.25755588632567344, 0.2572062776940953, 0.25796092421027844,
            0.25707585934483496, 0.2568003682029987, 0.25753879623656034, 0.257393611050356, 0.2567670207085225,
            0.25743118246478763, 0.2576003663368104, 0.25733280163285793, 0.25709939142764926, 0.2577108364808666,
            0.2562065013085536, 0.2577417667215461, 0.2582216495648729, 0.2584403118442513, 0.26050359308476495,
            0.25893093663829747, 0.2598716738779213, 0.2611278142798217, 0.2618054963393451, 0.262103750729971,
            0.2626562241770834, 0.2627485327893845, 0.2632790897866491, 0.26409094858507026, 0.26600277867816347,
            0.26576934730499263, 0.2648262062029826, 0.2630944351462501, 0.26434486509235705, 0.2654328766499509,
        ]
    return [
        0.2694457145595728, 0.26799077944617933, 0.256510523001419, 0.25460422667243016, 0.2533281045843388,
        0.2578213776344389, 0.2527857769335022, 0.26334003428378006, 0.26143100520722745, 0.2669558577590038,
        0.2762699892055634, 0.2752290318620399, 0.27494310067763844, 0.2755003993017723, 0.2809793646566003,
        0.2857397293977338, 0.28380726865622613, 0.282791341500958, 0.28035254600305476, 0.28070523035134176,
        0.27813541177349665, 0.2792082977934352, 0.27595627245820603, 0.27601938004944526, 0.27367639056118165,
        0.2733357317894217, 0.27204594379926217, 0.2718901979325224, 0.27087269702636424, 0.27169536333186495,
        0.2711758151532329, 0.2690050439880562, 0.26775745679670565, 0.2691191860381901, 0.2690464783966397,
        0.2683413967789662, 0.2678609456197341, 0.26949434978616094, 0.2693370034663258, 0.2737809803209384,
    ]


def od_squares(which: Int) -> List[Float64]:
    """The curve as the learner holds it: the mean squared errors."""
    var curve = od_curve(which)
    for i in range(len(curve)):  # small-loop(40 rounds)
        curve[i] = curve[i] * curve[i]
    return curve^


def od_stops(which: Int) -> List[Int]:
    """The printed tree counts: Wilcoxon then IncToDec, od_wait 1, 3, 8, each over its five thresholds."""
    if which == 0:
        return [13, 7, 5, 3, 2, 13, 7, 5, 4, 4, 13, 9, 9, 9, 9, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 11, 9, 9, 9, 9]
    if which == 1:
        return [40, 32, 25, 10, 4, 40, 32, 25, 10, 10, 40, 32, 30, 29, 29,
                40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40]
    return [40, 40, 16, 10, 6, 40, 40, 16, 10, 10, 40, 40, 16, 15, 15,
            40, 40, 40, 40, 11, 40, 40, 40, 40, 11, 40, 40, 40, 40, 15]


def od_case(at: Int) raises -> OverfittingDetector:
    """The detector of case `at` as a fit under RMSE builds it. CatBoost holds the threshold in float32."""
    var waits: List[Int] = [1, 3, 8]
    var wilcoxon: List[Float64] = [0.01, 0.05, 0.1, 0.3, 0.5]
    var inc_to_dec: List[Float64] = [1e-6, 1e-3, 0.05, 0.3, 0.6]
    var first = at < OD_CASES // 2
    var level = wilcoxon[at % 5] if first else inc_to_dec[at % 5]
    return make_overfitting_detector(
        od_type_for_loss(OD_WILCOXON if first else OD_INC_TO_DEC, "RMSE", True), False, Float64(Float32(level)),
        waits[(at % (OD_CASES // 2)) // 5], True,
    )


def od_tied_curve() -> List[Float64]:
    """1, 2, 3, 4, 5, read as they are: three equal steps up are one run of ties, W = 6, its mean 3 and its variance
    3 x 4 x 7 / 24 - (27 - 3) / 48 = 3: z = sqrt(3), p = 0.083. Below 0.1, so the fourth round stops; without the ties'
    term the variance is 3.5, p 0.109, and the fifth does."""
    return [1.0, 2.0, 3.0, 4.0, 5.0]


def od_tied_detector() raises -> OverfittingDetector:
    return make_overfitting_detector(OD_WILCOXON, False, 0.1, 1, True)


def od_judge(got: Int, want: Int, which: Int, at: Int) raises:
    require(got == want, "curve " + String(which) + " case " + String(at) + ": stopped at tree " + String(got)
            + ", CatBoost at " + String(want))
