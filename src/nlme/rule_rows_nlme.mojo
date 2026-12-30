# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE NONLINEAR MIXED-EFFECTS FITS (lane w1120b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/
rule_door.mojo THE RULE INTERFACE): `rule_rows_nlme(operation, ask, made)`, as autograd/member_family.mojo asks a family of
classes (A LINE: the methods | the form | the fitted attribute | the parameters | the statement). The family's own
range of rule numbers is MEMBER_FIRST + 18 * MEMBER_WIDTH; the door routes NonlinearMixedEffects here (its member
family's unit, `pharma`, beside the drug studies' functions: pharmadev/rule_rows_pharma.mojo).

THE TABLE HOLDS NO LINE YET, AND THIS SAYS WHY IN WORDS (a refusal's path only). The estimates of a fit solve
dOFV / d rho = 0, the engine answers the inverse of that system's Jacobian (`ofv_hessian_inverse_`, lane w1116c) and its
stationarity (`gradient_`), and the implicit rule would be

    to the data:   -(d (dOFV / d rho) / d DV)' lambda,     lambda = ofv_hessian_inverse_ (d answer / d rho)' G

What is missing is the mixed derivative, and it cannot be stated as a program over pharmacometrics.simulate with
sensitivity='params' for the conditional methods (FOCE, FOCEI, Laplace, the default among them):
  - Written the other way round, (d (dOFV / d rho) / d DV)' lambda is the derivative along lambda, in rho, of the
    OFV's gradient in the data. That gradient passes through each subject's mode eta-hat, which moves with the data
    by the EXACT Hessian of the subject's term in eta, and through log|M| at the mode: both are second derivatives of
    the structural model in its parameters, and their derivative along lambda is a third. The dosing engine answers
    first derivatives; the estimator's own passes carry second ones (nlme/passes.mojo: D_s D_t f), no third.
  - FO alone closes with first derivatives (its objective is a quadratic in the data at eta = 0), with the
    derivative along lambda taken as the engine's own covariance step takes one (a central difference of an exact
    first-order quantity: nlme/driver.mojo NLME_R_STEP).
  - A rule also has to read the fit's records (the dosing columns AMT, RATE, EVID .. are keywords of fit, which the
    fitted state does not show and the session does not hand to a rule).
THE OUTPUT OF THE ENGINE THAT CLOSES IT, for every method, with no derivative order the passes do not have: the
gradient of the OFV in the observations at GIVEN parameters, d OFV / d DV (rho), one number an observation, exact from
what the final stage already holds (per observation 2 (y - f) / V and the implicit direction alpha of nlme/passes.mojo
stage 3 times dl / (d eta d y)); the rule is then two reads of it, at rho + h lambda and rho - h lambda, and one
difference, as the covariance step's R is. Until the engine answers it, a backward through a fit of this class is
refused in the words below; ~/mojolearn-evidence/w1120b/mechanism.md has the derivation.

WHICH UNIT COMPILES IT: `pharma`, which holds the member family of the class; the single library calls it from
autograd/rule_rows.mojo.

CARE: RULE_OP_WORDS is asked on a refusal's path only; every other question finds no line (one pass over an empty
table, once per method node per session). State: none. Unsafe memory operations: none."""
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade

#: no method of the class has a rule yet (module note); a line is added here when the engine answers what one needs
comptime NLME_LINES: StaticString = """
"""


struct NlmeRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 18 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return NLME_LINES

    @staticmethod
    def words(name: String) raises -> String:
        if not name.startswith("NonlinearMixedEffects."):
            return String("")
        return String(". No rule goes through this fit: its estimates solve dOFV / d(estimates) = 0, and how that "
                      + "system moves with the observations passes through each subject's fitted random effects, a "
                      + "third derivative of the structural model for FOCE, FOCEI and Laplace that neither the "
                      + "estimator nor pharmacometrics.simulate answers. pharmacometrics.simulate has the gradient of "
                      + "its amounts in the model's parameters; the observations, the times and the dosing columns "
                      + "of predict and simulate are records and take none: fit on detached tensors")


def rule_rows_nlme(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the nonlinear mixed-effects fits' rows to one question of the rule door (module note)."""
    return member_rows_of[NlmeRules](operation, ask, made)
